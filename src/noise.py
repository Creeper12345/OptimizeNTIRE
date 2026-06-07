"""
noise.py — 添加高斯白噪声（AWGN）
对应 NTIRE Dn50 设定：y = x + n,  n ~ N(0, sigma^2)，sigma = 50/255
"""

import numpy as np

SIGMA_DEFAULT = 50.0 / 255.0  # NTIRE Dn50 标准噪声强度


def add_gaussian_noise(
    clean: np.ndarray,
    sigma: float = SIGMA_DEFAULT,
    seed: int = 42,
) -> np.ndarray:
    """
    向 clean patch 添加高斯噪声，结果 clip 到 [0, 1]。

    Parameters
    ----------
    clean : ndarray, float64 in [0, 1]
    sigma : 噪声标准差（图像范围为 [0,1] 时，50/255 ≈ 0.196）
    seed  : 随机种子

    Returns
    -------
    noisy : ndarray, same shape as clean, float64 in [0, 1]
    """
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma, size=clean.shape)
    return np.clip(clean + noise, 0.0, 1.0)
