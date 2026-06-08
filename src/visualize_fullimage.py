"""
visualize_fullimage.py — 对完整 HR 图像去噪，输出全图指标和代表性可视化

默认行为：
  - 处理 data/DIV2K_valid_HR/ 中全部 PNG（默认 100 张）
  - 计算每张图的全图 PSNR / SSIM，保存到 results/fullimg_metrics.csv
  - 自动挑选 N_VISUAL 张最有代表性的图，生成：
      results/fullimg_case{N}.png  — 全图六方法对比 + 黄框标出放大区域
      results/fullimg_zoom{N}.png  — 放大区域 2×4 精细对比（含 PSNR/SSIM）

用法：
    python src/visualize_fullimage.py               # 全部图像
    python src/visualize_fullimage.py --n 50        # 随机选 50 张
    python src/visualize_fullimage.py --seed 7      # 换随机种子
"""

import os, sys, time, argparse
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, os.path.dirname(__file__))
from noise   import add_gaussian_noise, SIGMA_DEFAULT
from metrics import psnr, ssim
from run_experiment import _apply_method, METHODS

DATA_DIR    = os.path.join(os.path.dirname(__file__), '..', 'data', 'DIV2K_valid_HR')
RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

N_VISUAL = 3   # 生成完整可视化图的张数

# 全图迭代数适当减少（全图更大，更少迭代已充分收敛）
FULLIMG_METHODS = {
    'Noisy':         None,
    'Gaussian':      METHODS['Gaussian'],
    'Tikhonov':      METHODS['Tikhonov'],
    'TV-PDHG':       (METHODS['TV-PDHG'][0],      {**METHODS['TV-PDHG'][1],      'max_iter': 20}),
    'TV-ADMM':       (METHODS['TV-ADMM'][0],      {**METHODS['TV-ADMM'][1],      'max_iter': 15}),
    'Wavelet-ISTA':  (METHODS['Wavelet-ISTA'][0],  {**METHODS['Wavelet-ISTA'][1],  'max_iter': 20}),
    'Wavelet-FISTA': (METHODS['Wavelet-FISTA'][0], {**METHODS['Wavelet-FISTA'][1], 'max_iter': 20}),
}
METHOD_NAMES = list(FULLIMG_METHODS.keys())


def load_full(png_path: str, seed: int = 42):
    clean = np.array(Image.open(png_path).convert('RGB'), dtype=np.float64) / 255.0
    noisy = add_gaussian_noise(clean, sigma=SIGMA_DEFAULT, seed=seed)
    return clean, noisy


def denoise_all(noisy: np.ndarray) -> dict:
    results = {}
    for name, spec in FULLIMG_METHODS.items():
        if spec is None:
            results[name] = noisy
        else:
            fn, kwargs = spec
            out = _apply_method(fn, noisy, kwargs)
            results[name] = out['denoised']
    return results


def pick_zoom(clean: np.ndarray, size: int = 256) -> tuple:
    """自动选取局部方差最大的区域（即纹理最丰富处）"""
    h, w = clean.shape[:2]
    gray = clean.mean(axis=2)
    step = 64
    best, box = 0.0, (0, 0)
    for y in range(0, h - size, step):
        for x in range(0, w - size, step):
            score = gray[y:y+size, x:x+size].std()
            if score > best:
                best, box = score, (y, x)
    return box   # (top, left)


def plot_fullimg(image_id, clean, noisy, results, case_idx):
    show_order = ['Noisy', 'Gaussian', 'Tikhonov', 'TV-PDHG', 'TV-ADMM', 'Wavelet-ISTA']
    n_cols = 1 + len(show_order)   # Clean + 6 methods

    zoom_size = 256
    top, left = pick_zoom(clean, zoom_size)

    fig, axes = plt.subplots(1, n_cols, figsize=(4.2 * n_cols, 4.8))
    fig.patch.set_facecolor('#111')

    def show(ax, img, title):
        ax.imshow(np.clip(img, 0, 1))
        ax.set_title(title, color='white', fontsize=8.5, pad=3)
        ax.axis('off')
        rect = mpatches.Rectangle((left, top), zoom_size, zoom_size,
                                   linewidth=2, edgecolor='#f4d03f', facecolor='none')
        ax.add_patch(rect)

    show(axes[0], clean, 'Clean (reference)')
    for ax, name in zip(axes[1:], show_order):
        img = results[name]
        p = psnr(clean, img); s = ssim(clean, img)
        show(ax, img, f'{name}\n{p:.2f} dB / {s:.3f}')

    plt.suptitle(f'Full Image: DIV2K #{image_id}  (σ=50/255, RGB, {clean.shape[1]}×{clean.shape[0]})',
                 color='white', fontsize=10.5, y=1.01)
    plt.tight_layout(pad=0.3)
    out = os.path.join(RESULTS_DIR, f'fullimg_case{case_idx}.png')
    plt.savefig(out, dpi=120, bbox_inches='tight', facecolor='#111')
    plt.close()
    print(f'  [✓] fullimg_case{case_idx}.png')
    return top, left, zoom_size


def plot_zoom(image_id, clean, results, top, left, zoom_size, case_idx):
    show = {
        'Clean':         clean,
        'Noisy':         results['Noisy'],
        'Gaussian':      results['Gaussian'],
        'Tikhonov':      results['Tikhonov'],
        'TV-PDHG':       results['TV-PDHG'],
        'TV-ADMM':       results['TV-ADMM'],
        'Wavelet-ISTA':  results['Wavelet-ISTA'],
        'Wavelet-FISTA': results['Wavelet-FISTA'],
    }

    fig, axes = plt.subplots(2, 4, figsize=(14, 7.5))
    fig.patch.set_facecolor('#111')
    for ax, (name, img) in zip(axes.flatten(), show.items()):
        crop = np.clip(img[top:top+zoom_size, left:left+zoom_size], 0, 1)
        ax.imshow(crop)
        if name not in ('Clean', 'Noisy'):
            p = psnr(clean, img); s = ssim(clean, img)
            title = f'{name}\n{p:.2f} dB / {s:.3f}'
        else:
            title = name
        ax.set_title(title, color='white', fontsize=9.5, pad=4)
        ax.axis('off')

    plt.suptitle(f'Zoomed Region — DIV2K #{image_id}  (PSNR dB / SSIM)',
                 color='white', fontsize=10.5, y=1.01)
    plt.tight_layout(pad=0.4)
    out = os.path.join(RESULTS_DIR, f'fullimg_zoom{case_idx}.png')
    plt.savefig(out, dpi=140, bbox_inches='tight', facecolor='#111')
    plt.close()
    print(f'  [✓] fullimg_zoom{case_idx}.png')


def run(n: int = None, seed: int = 42):
    png_files = sorted(f for f in os.listdir(DATA_DIR) if f.lower().endswith('.png'))
    if not png_files:
        raise FileNotFoundError(f"找不到 PNG 文件：{DATA_DIR}")

    rng = np.random.default_rng(seed)
    if n is not None and n < len(png_files):
        png_files = list(rng.choice(png_files, size=n, replace=False))
        png_files.sort()

    total = len(png_files)
    print(f"\n全图去噪评测：{total} 张  |  方法数：{len(FULLIMG_METHODS)}")
    print(f"图像尺寸：约 2040×1356 RGB\n")

    records = []

    for idx, fname in enumerate(png_files):
        image_id = os.path.splitext(fname)[0]
        path = os.path.join(DATA_DIR, fname)
        t0 = time.time()
        clean, noisy = load_full(path, seed=seed + idx)
        results = denoise_all(noisy)
        elapsed = time.time() - t0

        row = {'image': image_id}
        for name in METHOD_NAMES:
            img = results[name]
            p = psnr(clean, img)
            s = ssim(clean, img)
            row[f'{name}_PSNR'] = round(p, 3)
            row[f'{name}_SSIM'] = round(s, 4)
        records.append(row)

        tv = row['TV-PDHG_PSNR']; ga = row['Gaussian_PSNR']
        print(f"  [{idx+1:03d}/{total}] {image_id}  "
              f"TV-PDHG={tv:.2f}  Gaussian={ga:.2f}  "
              f"Noisy={row['Noisy_PSNR']:.2f}  ({elapsed:.1f}s)")

    df = pd.DataFrame(records)
    csv_path = os.path.join(RESULTS_DIR, 'fullimg_metrics.csv')
    df.to_csv(csv_path, index=False)
    print(f"\n[✓] fullimg_metrics.csv 已保存（{total} 张）")

    # 汇总
    print(f"\n{'方法':<18} {'Avg PSNR':>10} {'Std':>7} {'Avg SSIM':>10} {'Std':>7}")
    print('-' * 57)
    for m in METHOD_NAMES:
        p_mean = df[f'{m}_PSNR'].mean(); p_std = df[f'{m}_PSNR'].std()
        s_mean = df[f'{m}_SSIM'].mean(); s_std = df[f'{m}_SSIM'].std()
        print(f"  {m:<16} {p_mean:>10.3f} {p_std:>7.3f} {s_mean:>10.4f} {s_std:>7.4f}")

    # 自动挑选 N_VISUAL 张最有代表性的图生成可视化
    # 策略：按 TV-PDHG PSNR 变化最大的区间等距取样（涵盖高/中/低质量）
    df_sorted = df.sort_values('TV-PDHG_PSNR').reset_index(drop=True)
    n_vis = min(N_VISUAL, total)
    indices = np.linspace(0, total - 1, n_vis, dtype=int)
    vis_rows = df_sorted.iloc[indices]

    print(f"\n生成 {n_vis} 张代表性可视化（覆盖高/中/低质量场景）：")
    for case_idx, (_, row) in enumerate(vis_rows.iterrows(), 1):
        image_id = row['image']
        print(f"\n  Case {case_idx}: DIV2K #{image_id}  "
              f"(TV-PDHG={row['TV-PDHG_PSNR']:.2f} dB)")
        path = os.path.join(DATA_DIR, f'{image_id}.png')
        clean, noisy = load_full(path, seed=seed)
        results = denoise_all(noisy)
        top, left, zoom_size = plot_fullimg(image_id, clean, noisy, results, case_idx)
        plot_zoom(image_id, clean, results, top, left, zoom_size, case_idx)

    print(f"\n完成。可视化图：results/fullimg_case*.png  results/fullimg_zoom*.png")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--n',    type=int, default=None, help='处理图像数（默认全部）')
    parser.add_argument('--seed', type=int, default=42,   help='随机种子')
    args = parser.parse_args()
    run(n=args.n, seed=args.seed)
