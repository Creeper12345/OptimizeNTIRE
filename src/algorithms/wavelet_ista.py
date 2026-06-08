"""
wavelet_ista.py — Wavelet-L1 去噪：近似点梯度法（ISTA）
对应教材 §8.1 近似点梯度法，正文 p.345，全书 p.359。
书中 p.367-370 推导了小波去噪的具体应用。

模型：min_u  (1/2)||u - y||^2 + lam * ||Wu||_1

ISTA 迭代（步长 t < 1/L，L=1）：
  u^{k+1} = W^{-1}[ S_{t*lam}( W( u^k - t*(u^k - y) ) ) ]
收敛率（Theorem 8.3）：O(1/k)

注：t=1 时一步即收敛；设 t<1 是为了展示迭代过程和收敛曲线。
"""

import numpy as np
import time
from .wavelet_utils import wavedec2, waverec2, soft_threshold


def _obj(u, y, lam):
    coeffs, _, _ = wavedec2(u, level=3)
    l1 = sum(np.sum(np.abs(c)) for detail in coeffs[1:] for c in detail)
    return 0.5 * np.sum((u - y) ** 2) + lam * l1


def denoise(
    noisy: np.ndarray,
    lam: float = 0.3,
    step: float = 0.6,
    max_iter: int = 30,
    **kwargs,
) -> dict:
    """
    Wavelet-L1 去噪，ISTA。

    Returns
    -------
    dict: denoised, obj_curve, time_curve（每步累计耗时，用于 obj vs time 比较）, runtime
    """
    t0 = time.time()
    y = noisy.copy()
    u = y.copy()

    obj_curve  = []
    time_curve = []   # 每步结束的累计时间（秒）

    for _ in range(max_iter):
        u_grad = (1 - step) * u + step * y
        coeffs, pad, orig_shape = wavedec2(u_grad, level=3)
        coeffs = soft_threshold(coeffs, lam * step)
        u = waverec2(coeffs, pad, orig_shape)

        obj_curve.append(_obj(u, y, lam))
        time_curve.append(time.time() - t0)

    result = np.clip(u, 0.0, 1.0)
    return dict(denoised=result, obj_curve=obj_curve,
                time_curve=time_curve, runtime=time_curve[-1])
