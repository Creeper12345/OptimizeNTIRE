"""
metrics.py — PSNR 和 SSIM 计算（纯 numpy 实现，无需 scikit-image）
图像范围统一为 [0, 1]。
"""

import numpy as np


def psnr(clean: np.ndarray, denoised: np.ndarray) -> float:
    """Peak Signal-to-Noise Ratio (dB)，data_range=1.0"""
    mse = np.mean((clean.astype(np.float64) - denoised.astype(np.float64)) ** 2)
    if mse == 0:
        return float('inf')
    return 10.0 * np.log10(1.0 / mse)


def ssim(clean: np.ndarray, denoised: np.ndarray, window_size: int = 11) -> float:
    """
    Structural Similarity Index（纯 numpy 实现）
    参考: Wang et al. (2004), data_range=1.0
    """
    C1 = (0.01) ** 2
    C2 = (0.03) ** 2

    x = clean.astype(np.float64)
    y = denoised.astype(np.float64)

    # Gaussian 加权窗口
    half = window_size // 2
    coords = np.arange(-half, half + 1)
    g1d = np.exp(-coords ** 2 / (2 * 1.5 ** 2))
    g1d /= g1d.sum()
    kernel = np.outer(g1d, g1d)

    def conv(img):
        from numpy.lib.stride_tricks import sliding_window_view
        h, w = img.shape
        # pad
        p = half
        img_pad = np.pad(img, p, mode='reflect')
        patches = sliding_window_view(img_pad, (window_size, window_size))
        return (patches * kernel).sum(axis=(-2, -1))

    mu_x  = conv(x)
    mu_y  = conv(y)
    mu_x2 = conv(x * x)
    mu_y2 = conv(y * y)
    mu_xy = conv(x * y)

    sigma_x2 = mu_x2 - mu_x ** 2
    sigma_y2 = mu_y2 - mu_y ** 2
    sigma_xy = mu_xy - mu_x * mu_y

    numer = (2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)
    denom = (mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x2 + sigma_y2 + C2)

    return float(np.mean(numer / denom))
