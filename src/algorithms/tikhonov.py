"""
tikhonov.py — Tikhonov / L2 正则化去噪（FFT 闭式解）
对应教材第6章梯度下降法的光滑目标问题，此处用 FFT 直接求解。

模型：min_u  (1/2)||u - y||^2 + (lam/2)||grad u||^2
       => (I + lam * L)u = y   （L 为拉普拉斯算子）
FFT 域：û = ŷ / (1 + lam * |freq|^2)
"""

import numpy as np
import time


def denoise(
    noisy: np.ndarray,
    lam: float = 0.05,
    **kwargs,
) -> dict:
    """
    Tikhonov 去噪，FFT 闭式解。

    Parameters
    ----------
    noisy : ndarray (H, W), float64 in [0, 1]
    lam   : 正则化参数，越大越平滑（建议 0.02~0.15）

    Returns
    -------
    dict with keys: denoised, obj_curve, runtime
    """
    t0 = time.time()

    h, w = noisy.shape
    # 构造拉普拉斯算子的频域特征值
    # Δu ≈ L u，离散 Laplacian 的 FFT 特征值
    freq_h = 2 * np.pi * np.fft.fftfreq(h)
    freq_w = 2 * np.pi * np.fft.fftfreq(w)
    FH, FW = np.meshgrid(freq_h, freq_w, indexing='ij')
    # |freq|^2 用离散版本（与差分算子对应）
    eigen = (2 - 2 * np.cos(FH)) + (2 - 2 * np.cos(FW))

    y_hat = np.fft.fft2(noisy)
    u_hat = y_hat / (1.0 + lam * eigen)
    result = np.real(np.fft.ifft2(u_hat))
    result = np.clip(result, 0.0, 1.0)

    # 计算目标函数值（仅一步，无迭代）
    grad_h = np.diff(result, axis=0, append=result[-1:, :])
    grad_w = np.diff(result, axis=1, append=result[:, -1:])
    obj = 0.5 * np.sum((result - noisy) ** 2) + 0.5 * lam * np.sum(grad_h ** 2 + grad_w ** 2)

    runtime = time.time() - t0
    return dict(denoised=result, obj_curve=[obj], runtime=runtime)
