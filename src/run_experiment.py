"""
run_experiment.py — 主实验流程

用法：
    python src/run_experiment.py                          # 默认：10 张，256×256
    python src/run_experiment.py --n_images 5 --patch_size 128
    python src/run_experiment.py --n_images 10 --patch_size 256 --seed 42
"""

import os
import sys
import time
import argparse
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
from algorithms import wavelet_ista, wavelet_fista

# ── 方法注册表（含超参）────────────────────────────────────
METHODS = {
    'Noisy':           None,
    'Gaussian':        (gaussian.denoise,      {}),
    'Tikhonov':        (tikhonov.denoise,      {'lam': 0.5}),
    'TV-PDHG':         (tv_chambolle.denoise,  {'lam': 0.12, 'max_iter': 50}),
    'TV-ADMM':         (tv_admm.denoise,       {'lam': 0.12, 'max_iter': 40}),
    'Wavelet-ISTA':    (wavelet_ista.denoise,  {'lam': 0.3, 'step': 0.6, 'max_iter': 40}),
    'Wavelet-FISTA':   (wavelet_fista.denoise, {'lam': 0.3, 'step': 0.6, 'max_iter': 40}),
}

ITERATIVE = {'TV-PDHG', 'TV-ADMM', 'Wavelet-ISTA', 'Wavelet-FISTA'}

RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

N_VISUAL = 3   # 保存视觉对比的 patch 数量


def run(n_images: int = 10, patch_size: int = 256, seed: int = 42):
    print(f"\n{'='*58}")
    print(f"  图像去噪实验  n={n_images}  patch={patch_size}×{patch_size}  σ=50/255")
    print(f"{'='*58}\n")

    patches, names = load_patches(n_images=n_images, patch_size=patch_size, seed=seed)
    print(f"已加载 {len(patches)} 张 patch，shape={patches[0].shape}\n")

    records = []
    all_convergence = {m: [] for m in ITERATIVE}
    # 前 N_VISUAL 张的每种方法去噪结果
    visual_store = [{} for _ in range(min(N_VISUAL, len(patches)))]

    for idx, (clean, name) in enumerate(zip(patches, names)):
        noisy = add_gaussian_noise(clean, sigma=SIGMA_DEFAULT, seed=seed + idx)
        row = {'image': name}

        for method_name, spec in METHODS.items():
            if spec is None:
                denoised, runtime, obj_curve = noisy, 0.0, []
            else:
                fn, kwargs = spec
                t0 = time.time()
                out = fn(noisy, **kwargs)
                runtime = time.time() - t0
                denoised, obj_curve = out['denoised'], out['obj_curve']

            p = psnr(clean, denoised)
            s = ssim(clean, denoised)
            row[f'{method_name}_PSNR']    = round(p, 3)
            row[f'{method_name}_SSIM']    = round(s, 4)
            row[f'{method_name}_runtime'] = round(runtime, 3)

            if method_name in ITERATIVE and obj_curve:
                all_convergence[method_name].append(obj_curve)

            if idx < N_VISUAL:
                visual_store[idx][method_name] = denoised
                visual_store[idx].setdefault('Clean',     clean)
                visual_store[idx].setdefault('Noisy_img', noisy)

            print(f"  [{idx+1:02d}/{len(patches)}] {method_name:<16s} "
                  f"PSNR={p:.2f} dB  SSIM={s:.3f}  t={runtime:.2f}s")

        records.append(row)
        print()

    df = pd.DataFrame(records)

    # ── metrics.csv ──────────────────────────────────────────
    df.to_csv(os.path.join(RESULTS_DIR, 'metrics.csv'), index=False)
    print(f"[✓] metrics.csv 已保存")

    # ── summary_table.md ─────────────────────────────────────
    lines = [
        "# 实验结果汇总\n",
        f"数据集：DIV2K validation (LR ×4 mild)  |  n={n_images}  |  "
        f"patch={patch_size}×{patch_size}  |  σ=50/255  |  seed={seed}\n",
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
    print(f"[✓] summary_table.md 已保存")

    # ── 可视化对比（前 N_VISUAL 张）──────────────────────────
    for i, (vp, name) in enumerate(zip(visual_store, names[:N_VISUAL])):
        _plot_visual(vp, df, name, i, n_images)

    # ── 收敛曲线 ─────────────────────────────────────────────
    _plot_convergence(all_convergence)

    # ── 柱状图 ───────────────────────────────────────────────
    _plot_bars(df)

    print("\n实验完成，结果保存在 results/")


# ── 绘图函数 ─────────────────────────────────────────────────

def _plot_visual(vp, df, name, idx, n_total):
    order  = ['Clean', 'Noisy_img', 'Gaussian', 'Tikhonov',
              'TV-PDHG', 'TV-ADMM', 'Wavelet-ISTA', 'Wavelet-FISTA']
    labels = {
        'Clean':         'Clean (ground truth)',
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
            ax.imshow(img, cmap='gray', vmin=0, vmax=1)
        ax.set_title(labels[key], fontsize=9.5)
        ax.axis('off')

    plt.suptitle(f'Case {idx+1}/{n_total}: {name}  (PSNR dB / SSIM)', fontsize=12)
    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, f'visual_case{idx+1}.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[✓] visual_case{idx+1}.png 已保存")


def _plot_convergence(all_convergence):
    colors = {
        'TV-PDHG':       '#e63946',
        'TV-ADMM':       '#457b9d',
        'Wavelet-ISTA':  '#2a9d8f',
        'Wavelet-FISTA': '#f4a261',
    }

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # 左：所有迭代方法（归一化，log 纵轴）
    ax = axes[0]
    for method, curves in all_convergence.items():
        if not curves:
            continue
        avg = np.mean([np.array(c) for c in curves], axis=0)
        ax.semilogy(avg / avg[0], label=method,
                    color=colors[method], linewidth=2)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Normalized objective (log)')
    ax.set_title('Convergence — All Iterative Methods')
    ax.legend(); ax.grid(True, alpha=0.3)

    # 右：ISTA vs FISTA（线性纵轴，突出加速效果）
    ax = axes[1]
    for method in ('Wavelet-ISTA', 'Wavelet-FISTA'):
        curves = all_convergence.get(method, [])
        if not curves:
            continue
        avg = np.mean([np.array(c) for c in curves], axis=0)
        ax.plot(avg / avg[0], label=method,
                color=colors[method], linewidth=2)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Normalized objective')
    ax.set_title('ISTA vs FISTA — Nesterov Acceleration')
    ax.legend(); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, 'convergence_curves.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[✓] convergence_curves.png 已保存")


def _plot_bars(df):
    methods = list(METHODS.keys())
    colors  = ['#aaa', '#4e9af1', '#f4a261', '#e63946', '#457b9d', '#2a9d8f', '#264653']

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    x = np.arange(len(methods))

    for ax, metric, ylabel, ylim in [
        (axes[0], 'PSNR', 'PSNR (dB)',  (12, 26)),
        (axes[1], 'SSIM', 'SSIM',       (0,  0.75)),
    ]:
        avgs = [df[f'{m}_{metric}'].mean() for m in methods]
        stds = [df[f'{m}_{metric}'].std()  for m in methods]
        bars = ax.bar(x, avgs, color=colors, width=0.6, edgecolor='white',
                      yerr=stds, capsize=4, error_kw={'elinewidth': 1.2})
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=25, ha='right', fontsize=9.5)
        ax.set_ylabel(ylabel); ax.set_ylim(*ylim)
        ax.set_title(f'Average {metric} (n=10, 256×256, σ=50/255)')
        for bar, val in zip(bars, avgs):
            fmt = f'{val:.2f}' if metric == 'PSNR' else f'{val:.3f}'
            ax.text(bar.get_x() + bar.get_width()/2,
                    val + (0.12 if metric == 'PSNR' else 0.007),
                    fmt, ha='center', fontsize=8.5)
        ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, 'bar_charts.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[✓] bar_charts.png 已保存")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Classical optimization denoising benchmark')
    parser.add_argument('--n_images',   type=int, default=10,  help='Number of images')
    parser.add_argument('--patch_size', type=int, default=256, help='Patch size')
    parser.add_argument('--seed',       type=int, default=42,  help='Random seed')
    args = parser.parse_args()
    run(n_images=args.n_images, patch_size=args.patch_size, seed=args.seed)
