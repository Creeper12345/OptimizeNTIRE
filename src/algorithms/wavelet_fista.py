"""
wavelet_fista.py — Wavelet-L1 去噪：FISTA（Nesterov 加速近似点梯度法）
对应教材 §8.2 Nesterov 加速算法（p.375），书中 p.382-385 推导了 Wavelet-FISTA。

FISTA 迭代（书中 p.384，式 8.2.6）：
  y^k = u^{k-1} + (k-2)/(k+1) * (u^{k-1} - u^{k-2})   ← Nesterov 动量
  u^k = prox_{t*lam||W.||_1}( y^k - t * (y^k - noisy) )

收敛率（Theorem 8.5）：O(1/k^2)，优于 ISTA 的 O(1/k)。
"""

import numpy as np
import time
from .wavelet_utils import wavedec2, waverec2, soft_threshold


def _obj(u, y, lam):
    coeffs, pad, orig_shape = wavedec2(u, level=3)
    l1 = sum(np.sum(np.abs(c)) for detail in coeffs[1:] for c in detail)
    return 0.5 * np.sum((u - y) ** 2) + lam * l1


def _prox_wavelet(v, y, step, lam):
    """proximal step：梯度步 + 小波软阈值"""
    v_grad = v - step * (v - y)
    coeffs, pad, orig_shape = wavedec2(v_grad, level=3)
    coeffs = soft_threshold(coeffs, lam * step)
    return waverec2(coeffs, pad, orig_shape)


def denoise(
    noisy: np.ndarray,
    lam: float = 0.05,
    step: float = 0.5,
    max_iter: int = 100,
    **kwargs,
) -> dict:
    """
    Wavelet-L1 去噪，FISTA。

    Parameters
    ----------
    noisy    : ndarray (H, W), float64 in [0, 1]
    lam      : 软阈值参数
    step     : 梯度步长（与 ISTA 保持一致以便对比）
    max_iter : 迭代次数

    Returns
    -------
    dict with keys: denoised, obj_curve, runtime
    """
    t0 = time.time()

    y = noisy.copy()
    u_prev = y.copy()
    u      = y.copy()

    obj_curve = []
    for k in range(1, max_iter + 1):
        # Nesterov 动量（书中式 8.2.5）
        momentum = (k - 2) / (k + 1)
        v = u + momentum * (u - u_prev)

        # 近端步
        u_prev = u
        u = _prox_wavelet(v, y, step, lam)

        obj_curve.append(_obj(u, y, lam))

    result = np.clip(u, 0.0, 1.0)
    runtime = time.time() - t0
    return dict(denoised=result, obj_curve=obj_curve, runtime=runtime)
