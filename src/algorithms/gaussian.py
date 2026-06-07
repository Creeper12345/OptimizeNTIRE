"""
gaussian.py — 高斯滤波基线（非优化方法，仅作对比）
使用 numpy 卷积实现，不依赖外部库。
"""

import numpy as np
import time


def _gaussian_kernel(size: int = 7, sigma: float = 1.5) -> np.ndarray:
    half = size // 2
    coords = np.arange(-half, half + 1)
    g1d = np.exp(-coords ** 2 / (2 * sigma ** 2))
    g1d /= g1d.sum()
    return np.outer(g1d, g1d)


def denoise(
    noisy: np.ndarray,
    sigma_blur: float = 1.5,
    kernel_size: int = 7,
    **kwargs,
) -> dict:
    """
    高斯平滑去噪。

    Returns
    -------
    dict with keys: denoised, obj_curve, runtime
    """
    t0 = time.time()

    kernel = _gaussian_kernel(kernel_size, sigma_blur)
    half = kernel_size // 2

    # 反射填充 + 逐像素卷积（简洁版，不追求速度）
    padded = np.pad(noisy, half, mode='reflect')
    from numpy.lib.stride_tricks import sliding_window_view
    patches = sliding_window_view(padded, (kernel_size, kernel_size))
    result = (patches * kernel).sum(axis=(-2, -1))
    result = np.clip(result, 0.0, 1.0)

    runtime = time.time() - t0
    return dict(denoised=result, obj_curve=[], runtime=runtime)
