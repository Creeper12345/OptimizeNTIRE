"""
run_experiment.py — 主实验流程（支持彩色图像）

用法：
    python src/run_experiment.py                           # 默认：全部 100 张，256×256，彩色
    python src/run_experiment.py --n_images 10             # 快速测试
    python src/run_experiment.py --n_images 100 --seed 42  # 完整实验
"""

import os, sys, time, argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))

from dataset import load_patches
from noise   import add_gaussian_noise, SIGMA_DEFAULT
from metrics import psnr, ssim

from algorithms import gaussian, tikhonov, tv_chambolle, tv_admm
from algorithms import wavelet_ista, wavelet_fista, wavelet_admm

# ── 方法注册表 ─────────────────────────────────────────────
METHODS = {
    'Noisy':           None,
    'Gaussian':        (gaussian.denoise,      {}),
    'Tikhonov':        (tikhonov.denoise,      {'lam': 0.5}),
    'TV-PDHG':         (tv_chambolle.denoise,  {'lam': 0.12, 'max_iter': 25}),
    'TV-ADMM':         (tv_admm.denoise,       {'lam': 0.12, 'max_iter': 25}),
    'Wavelet-ISTA':    (wavelet_ista.denoise,  {'lam': 0.3,  'step': 0.6, 'max_iter': 30}),
    'Wavelet-FISTA':   (wavelet_fista.denoise, {'lam': 0.3,  'step': 0.6, 'max_iter': 30}),
    'Wavelet-ADMM':    (wavelet_admm.denoise,  {'lam': 0.3,  'rho': 1.0,  'max_iter': 30}),
}
ITERATIVE = {'TV-PDHG', 'TV-ADMM', 'Wavelet-ISTA', 'Wavelet-FISTA', 'Wavelet-ADMM'}

RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

N_VISUAL = 3   # 保存视觉对比的 case 数量


def _apply_method(fn, noisy: np.ndarray, kwargs: dict) -> dict:
    """
    对彩色图 (H,W,3) 逐通道调用单通道算法，汇总结果。
    对灰度图 (H,W) 直接调用。
    """
    if noisy.ndim == 2:
        return fn(noisy, **kwargs)

    channels, runtimes = [], []
    obj_curve = []
    for c in range(noisy.shape[2]):
        out = fn(noisy[:, :, c], **kwargs)
        channels.append(out['denoised'])
        runtimes.append(out['runtime'])
        if not obj_curve:
            obj_curve = out['obj_curve']   # 取第一通道的收敛曲线作代表

    denoised = np.clip(np.stack(channels, axis=2), 0.0, 1.0)
    return dict(denoised=denoised, obj_curve=obj_curve, runtime=sum(runtimes))


def run(n_images: int = 100, patch_size: int = 256, seed: int = 42):
    print(f"\n{'='*62}")
    print(f"  图像去噪实验  n={n_images}  patch={patch_size}×{patch_size}  σ=50/255  彩色")
    print(f"{'='*62}\n")

    patches, names = load_patches(n_images=n_images, patch_size=patch_size,
                                  seed=seed, grayscale=False)
    ch = 'RGB' if patches[0].ndim == 3 else 'Gray'
    print(f"已加载 {len(patches)} 张 patch，shape={patches[0].shape}  ({ch})\n")

    records = []
    all_convergence  = {m: [] for m in ITERATIVE}   # obj vs iteration
    all_time_curves  = {m: [] for m in ITERATIVE}   # time_curve per image
    visual_store = [{} for _ in range(min(N_VISUAL, len(patches)))]

    for idx, (clean, name) in enumerate(zip(patches, names)):
        noisy = add_gaussian_noise(clean, sigma=SIGMA_DEFAULT, seed=seed + idx)
        row = {'image': name}

        for method_name, spec in METHODS.items():
            if spec is None:
                denoised, runtime, obj_curve = noisy, 0.0, []
            else:
                fn, kwargs = spec
                out = _apply_method(fn, noisy, kwargs)
                denoised, runtime, obj_curve = out['denoised'], out['runtime'], out['obj_curve']

            p = psnr(clean, denoised)
            s = ssim(clean, denoised)
            row[f'{method_name}_PSNR']    = round(p, 3)
            row[f'{method_name}_SSIM']    = round(s, 4)
            row[f'{method_name}_runtime'] = round(runtime, 3)

            if method_name in ITERATIVE and obj_curve:
                all_convergence[method_name].append(obj_curve)
                tc = out.get('time_curve', []) if spec is not None else []
                if tc:
                    all_time_curves[method_name].append(tc)

            if idx < N_VISUAL:
                visual_store[idx][method_name] = denoised
                visual_store[idx].setdefault('Clean',     clean)
                visual_store[idx].setdefault('Noisy_img', noisy)

            print(f"  [{idx+1:03d}/{len(patches)}] {method_name:<16s} "
                  f"PSNR={p:.2f} dB  SSIM={s:.3f}  t={runtime:.2f}s")

        records.append(row)
        print()

    df = pd.DataFrame(records)

    # ── 保存结果 ────────────────────────────────────────────
    df.to_csv(os.path.join(RESULTS_DIR, 'metrics.csv'), index=False)
    print(f"[✓] metrics.csv")

    _save_summary(df, n_images, patch_size, seed)
    print(f"[✓] summary_table.md")

    for i, (vp, name) in enumerate(zip(visual_store, names[:N_VISUAL])):
        _plot_visual(vp, df, name, i, len(patches))

    _plot_convergence(all_convergence, all_time_curves)
    _plot_bars(df)

    print("\n完成。结果在 results/")


def _save_summary(df, n_images, patch_size, seed):
    lines = [
        "# 实验结果汇总\n",
        f"数据集：DIV2K validation (LR x4 mild) · n={n_images} · "
        f"patch={patch_size}x{patch_size} · RGB · σ=50/255 · seed={seed}\n",
        "| 方法 | Avg PSNR (dB) | Avg SSIM | Avg Runtime (s) |",
        "|------|--------------|---------|----------------|",
    ]
    for m in METHODS:
        lines.append(
            f"| {m} | {df[f'{m}_PSNR'].mean():.3f} ± {df[f'{m}_PSNR'].std():.3f}"
            f" | {df[f'{m}_SSIM'].mean():.4f} ± {df[f'{m}_SSIM'].std():.4f}"
            f" | {df[f'{m}_runtime'].mean():.3f} |"
        )
    with open(os.path.join(RESULTS_DIR, 'summary_table.md'), 'w') as f:
        f.write('\n'.join(lines))


def _plot_visual(vp, df, name, idx, n_total):
    order  = ['Clean', 'Noisy_img', 'Gaussian', 'Tikhonov',
              'TV-PDHG', 'TV-ADMM', 'Wavelet-ISTA', 'Wavelet-FISTA']
    labels = {
        'Clean':         'Clean (reference)',
        'Noisy_img':     f"Noisy\n{df['Noisy_PSNR'].iloc[idx]:.2f} dB / {df['Noisy_SSIM'].iloc[idx]:.3f}",
        'Gaussian':      f"Gaussian\n{df['Gaussian_PSNR'].iloc[idx]:.2f} dB / {df['Gaussian_SSIM'].iloc[idx]:.3f}",
        'Tikhonov':      f"Tikhonov (L2)\n{df['Tikhonov_PSNR'].iloc[idx]:.2f} dB / {df['Tikhonov_SSIM'].iloc[idx]:.3f}",
        'TV-PDHG':       f"TV-PDHG\n{df['TV-PDHG_PSNR'].iloc[idx]:.2f} dB / {df['TV-PDHG_SSIM'].iloc[idx]:.3f}",
        'TV-ADMM':       f"TV-ADMM\n{df['TV-ADMM_PSNR'].iloc[idx]:.2f} dB / {df['TV-ADMM_SSIM'].iloc[idx]:.3f}",
        'Wavelet-ISTA':  f"Wavelet-ISTA\n{df['Wavelet-ISTA_PSNR'].iloc[idx]:.2f} dB / {df['Wavelet-ISTA_SSIM'].iloc[idx]:.3f}",
        'Wavelet-FISTA': f"Wavelet-FISTA\n{df['Wavelet-FISTA_PSNR'].iloc[idx]:.2f} dB / {df['Wavelet-FISTA_SSIM'].iloc[idx]:.3f}",
    }

    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    for ax, key in zip(axes.flatten(), order):
        img = vp.get(key)
        if img is not None:
            # 彩色 (H,W,3) 或灰度 (H,W) 均正确显示
            if img.ndim == 3:
                ax.imshow(np.clip(img, 0, 1))
            else:
                ax.imshow(np.clip(img, 0, 1), cmap='gray')
        ax.set_title(labels[key], fontsize=9.5)
        ax.axis('off')

    plt.suptitle(f'Case {idx+1}/{n_total}: {name}  (PSNR dB / SSIM)', fontsize=12)
    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, f'visual_case{idx+1}.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[✓] visual_case{idx+1}.png")


def _plot_convergence(all_convergence, all_time_curves=None):
    colors  = {'TV-PDHG':'#e63946', 'TV-ADMM':'#457b9d',
               'Wavelet-ISTA':'#2a9d8f', 'Wavelet-FISTA':'#f4a261',
               'Wavelet-ADMM':'#9b59b6'}
    styles  = {'TV-PDHG':'-', 'TV-ADMM':'--',
               'Wavelet-ISTA':'-', 'Wavelet-FISTA':'--', 'Wavelet-ADMM':':'}

    has_time = all_time_curves and any(v for v in all_time_curves.values())
    n_rows = 2 if has_time else 1
    fig, axes = plt.subplots(n_rows, 2, figsize=(13, 5 * n_rows))
    if n_rows == 1:
        axes = axes.reshape(1, 2)

    # ── 行 0：obj vs iteration ─────────────────────────────
    for col, (group, title) in enumerate([
        (('TV-PDHG', 'TV-ADMM'),                    'Q2a: TV — PDHG vs ADMM'),
        (('Wavelet-ISTA','Wavelet-FISTA','Wavelet-ADMM'), 'Q2b: Wavelet-L1 — ISTA / FISTA / ADMM'),
    ]):
        ax = axes[0, col]
        for method in group:
            curves = all_convergence.get(method, [])
            if not curves:
                continue
            avg = np.mean([np.array(c) for c in curves], axis=0)
            ax.semilogy(avg / avg[0], label=method,
                        color=colors[method], linestyle=styles[method], linewidth=2)
        ax.set_xlabel('Iteration', fontsize=10)
        ax.set_ylabel('Normalized objective (log)', fontsize=10)
        ax.set_title(title + '\n[obj vs iteration]', fontsize=10)
        ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

    # ── 行 1：obj vs wall-clock time（关键：体现每步真实成本）─
    if has_time:
        for col, (group, title) in enumerate([
            (('TV-PDHG', 'TV-ADMM'),                    'Q2a: TV — PDHG vs ADMM'),
            (('Wavelet-ISTA','Wavelet-FISTA','Wavelet-ADMM'), 'Q2b: Wavelet-L1 — ISTA / FISTA / ADMM'),
        ]):
            ax = axes[1, col]
            for method in group:
                tcs  = all_time_curves.get(method, [])
                objs = all_convergence.get(method, [])
                if not tcs or not objs:
                    continue
                # 对齐长度并取均值
                min_len = min(len(t) for t in tcs)
                avg_t   = np.mean([np.array(t[:min_len]) for t in tcs], axis=0) * 1000  # ms
                avg_obj = np.mean([np.array(o[:min_len]) for o in objs], axis=0)
                ax.semilogy(avg_t, avg_obj / avg_obj[0], label=method,
                            color=colors[method], linestyle=styles[method], linewidth=2)
            ax.set_xlabel('Wall-clock time (ms)', fontsize=10)
            ax.set_ylabel('Normalized objective (log)', fontsize=10)
            ax.set_title(title + '\n[obj vs time — 正确的速度对比]', fontsize=10)
            ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

    plt.suptitle('Convergence: Same Model, Different Solvers', fontsize=12)
    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, 'convergence_curves.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[✓] convergence_curves.png")


def _plot_bars(df):
    methods = list(METHODS.keys())
    colors  = ['#aaa','#4e9af1','#f4a261','#e63946','#457b9d','#2a9d8f','#264653']

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    x = np.arange(len(methods))

    for ax, metric, ylabel, ylim in [
        (axes[0], 'PSNR', 'PSNR (dB)', (10, 30)),
        (axes[1], 'SSIM', 'SSIM',      (0, 0.85)),
    ]:
        avgs = [df[f'{m}_{metric}'].mean() for m in methods]
        stds = [df[f'{m}_{metric}'].std()  for m in methods]
        bars = ax.bar(x, avgs, color=colors, width=0.6, edgecolor='white',
                      yerr=stds, capsize=4, error_kw={'elinewidth': 1.2})
        ax.set_xticks(x); ax.set_xticklabels(methods, rotation=25, ha='right', fontsize=9.5)
        ax.set_ylabel(ylabel); ax.set_ylim(*ylim)
        ax.set_title(f'Average {metric}  (n={len(df)}, {patch_size if "patch_size" in dir() else 256}x256, RGB, σ=50/255)')
        for bar, val in zip(bars, avgs):
            fmt = f'{val:.2f}' if metric == 'PSNR' else f'{val:.3f}'
            ax.text(bar.get_x()+bar.get_width()/2,
                    val + (0.15 if metric=='PSNR' else 0.008),
                    fmt, ha='center', fontsize=8.5)
        ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, 'bar_charts.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[✓] bar_charts.png")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Classical optimization denoising benchmark')
    parser.add_argument('--n_images',   type=int, default=100, help='Number of images (default: all 100)')
    parser.add_argument('--patch_size', type=int, default=256, help='Patch size')
    parser.add_argument('--seed',       type=int, default=42,  help='Random seed')
    args = parser.parse_args()
    patch_size = args.patch_size
    run(n_images=args.n_images, patch_size=args.patch_size, seed=args.seed)
