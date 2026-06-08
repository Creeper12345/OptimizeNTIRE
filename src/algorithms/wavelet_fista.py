"""
wavelet_fista.py — Wavelet-L1 去噪：FISTA（Nesterov 加速近似点梯度法）
对应教材 §8.2 Nesterov 加速算法，正文 p.359，全书 p.375。
书中 p.382-385 推导了 Wavelet-FISTA 应用。

FISTA 迭代（书中式 8.2.6）：
  v^k = u^{k-1} + (k-2)/(k+1) * (u^{k-1} - u^{k-2})   ← Nesterov 动量
  u^k = prox_{t*lam}( v^k - t*(v^k - y) )
收敛率（Theorem 8.5）：O(1/k^2)，优于 ISTA 的 O(1/k)。

注意：FISTA 每步额外计算一次动量外推（O(N) 加法），per-step 开销略高于 ISTA。
正确比较应使用 "目标值 vs 实际耗时" 而非 "目标值 vs 迭代次数"。
"""

import numpy as np
import time
from .wavelet_utils import wavedec2, waverec2, soft_threshold


def _obj(u, y, lam):
    coeffs, pad, orig_shape = wavedec2(u, level=3)
    l1 = sum(np.sum(np.abs(c)) for detail in coeffs[1:] for c in detail)
    return 0.5 * np.sum((u - y) ** 2) + lam * l1


def _prox_wavelet(v, y, step, lam):
    v_grad = v - step * (v - y)
    coeffs, pad, orig_shape = wavedec2(v_grad, level=3)
    coeffs = soft_threshold(coeffs, lam * step)
    return waverec2(coeffs, pad, orig_shape)


def denoise(
    noisy: np.ndarray,
    lam: float = 0.3,
    step: float = 0.6,
    max_iter: int = 30,
    **kwargs,
) -> dict:
    """
    Wavelet-L1 去噪，FISTA。

    Returns
    -------
    dict: denoised, obj_curve, time_curve（每步累计耗时）, runtime
    """
    t0 = time.time()
    y = noisy.copy()
    u_prev = y.copy()
    u      = y.copy()

    obj_curve  = []
    time_curve = []

    for k in range(1, max_iter + 1):
        momentum = (k - 2) / (k + 1)
        v = u + momentum * (u - u_prev)   # 动量外推（额外 O(N) 开销）
        u_prev = u
        u = _prox_wavelet(v, y, step, lam)

        obj_curve.append(_obj(u, y, lam))
        time_curve.append(time.time() - t0)

    result = np.clip(u, 0.0, 1.0)
    return dict(denoised=result, obj_curve=obj_curve,
                time_curve=time_curve, runtime=time_curve[-1])
