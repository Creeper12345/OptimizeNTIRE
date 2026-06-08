"""
dataset.py — 读取 DIV2K LR mild 图像，裁 patch
图像归一化到 [0, 1]，默认保留 RGB 彩色。
"""

import os
import numpy as np
from PIL import Image

_DEFAULT_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'DIV2K_valid_HR')


def load_patches(
    data_dir: str = _DEFAULT_DIR,
    n_images: int = 100,
    patch_size: int = 256,
    seed: int = 42,
    grayscale: bool = False,
) -> tuple[list[np.ndarray], list[str]]:
    """
    从 DIV2K LR mild 中选 n_images 张图，每张随机裁 1 个 patch_size×patch_size patch。
    n_images >= 总图数时使用全部图像（按文件名排序后随机打乱）。

    Returns
    -------
    patches : list of ndarray
        grayscale=False → shape (H, W, 3), float64 in [0, 1]
        grayscale=True  → shape (H, W),    float64 in [0, 1]
    names   : list of str, 文件名（无扩展名）
    """
    rng = np.random.default_rng(seed)

    png_files = sorted(f for f in os.listdir(data_dir) if f.lower().endswith('.png'))
    if not png_files:
        raise FileNotFoundError(f"在 {data_dir} 中找不到 PNG 文件")

    n = min(n_images, len(png_files))
    selected = rng.choice(png_files, size=n, replace=False)

    patches, names = [], []
    for fname in selected:
        img = Image.open(os.path.join(data_dir, fname)).convert('RGB')
        if grayscale:
            img = img.convert('L')

        arr = np.array(img, dtype=np.float64) / 255.0

        h, w = arr.shape[:2]
        if h < patch_size or w < patch_size:
            img = img.resize((patch_size, patch_size), Image.BICUBIC)
            arr = np.array(img, dtype=np.float64) / 255.0
        else:
            top  = rng.integers(0, h - patch_size + 1)
            left = rng.integers(0, w - patch_size + 1)
            arr  = arr[top:top+patch_size, left:left+patch_size]

        patches.append(arr)
        names.append(os.path.splitext(fname)[0])

    return patches, names


if __name__ == '__main__':
    patches, names = load_patches(n_images=3)
    for p, n in zip(patches, names):
        print(f'{n}: shape={p.shape}, min={p.min():.3f}, max={p.max():.3f}')
