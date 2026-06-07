"""
dataset.py — 读取 DIV2K LR mild 图像，裁 256×256 patch
图像归一化到 [0, 1]，RGB 转灰度处理。
"""

import os
import numpy as np
from PIL import Image

# 数据目录（相对项目根目录）
_DEFAULT_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'DIV2K_valid_LR_mild')


def load_patches(
    data_dir: str = _DEFAULT_DIR,
    n_images: int = 10,
    patch_size: int = 256,
    seed: int = 42,
    grayscale: bool = True,
) -> tuple[list[np.ndarray], list[str]]:
    """
    从 DIV2K LR mild 中随机选 n_images 张图，每张裁 1 个 patch_size×patch_size patch。

    Returns
    -------
    patches : list of ndarray, shape (H, W) float64 in [0, 1]
    names   : list of str, 对应图像文件名（无扩展名）
    """
    rng = np.random.default_rng(seed)

    png_files = sorted(
        f for f in os.listdir(data_dir) if f.lower().endswith('.png')
    )
    if len(png_files) == 0:
        raise FileNotFoundError(f"在 {data_dir} 中找不到 PNG 文件")

    selected = rng.choice(png_files, size=min(n_images, len(png_files)), replace=False)

    patches, names = [], []
    for fname in selected:
        img = Image.open(os.path.join(data_dir, fname))
        if grayscale:
            img = img.convert('L')
        arr = np.array(img, dtype=np.float64) / 255.0  # [0, 1]

        # 随机裁 patch
        h, w = arr.shape[:2]
        if h < patch_size or w < patch_size:
            # 图太小则直接 resize 到 patch_size
            img_resized = img.resize((patch_size, patch_size), Image.BICUBIC)
            arr = np.array(img_resized, dtype=np.float64) / 255.0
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
