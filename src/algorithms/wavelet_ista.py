"""
wavelet_ista.py — Wavelet-L1 去噪：近似点梯度法（ISTA）
对应教材 §8.1 近似点梯度法（p.359），书中 p.367-370 推导了小波去噪应用。

模型（分解模型）：
  min_u  (1/2)||u - y||^2 + lam * ||W u||_1
  W 为小波变换（正交），||Wu||_1 = sum |wavelet coefficients|

由于 A = I（去噪），光滑部分梯度 = u - y，Lipschitz 常数 L = 1。
ISTA 迭代（书中式 8.1.6-8.1.7，步长 t = 1/L = 1）：
  u^{k+1} = W^{-1}[ S_{t*lam}( W(u^k - t*(u^k - y)) ) ]
           = W^{-1}[ S_{lam}( W(y + (1-t)(u^k - y)) ) ]  当 t=1 时
           = W^{-1}[ S_{lam}( W(y) ) ]  （t=1 时退化为一步软阈值，即 VisuShrink）

注：对于 A=I 的去噪问题，t=1 时 ISTA 一步即收敛（最优解就是 W^{-1}[S_{lam}(Wy)]）。
为展示收敛曲线，这里采用变步长/次优步长让迭代有意义，或记录每步目标值。
实际上我们记录每步目标函数值以展示教材 Theorem 8.3 的 O(1/k) 收敛。
"""

import numpy as np
import time
from .wavelet_utils import wavedec2, waverec2, soft_threshold


def _obj(u, y, lam, pad, orig_shape):
    coeffs, _, _ = wavedec2(u, level=3)
    l1 = sum(np.sum(np.abs(c)) for detail in coeffs[1:] for c in detail)
    return 0.5 * np.sum((u - y) ** 2) + lam * l1


def denoise(
    noisy: np.ndarray,
    lam: float = 0.05,
    step: float = 0.5,       # 步长 t < 1/L=1，保证迭代有意义
    max_iter: int = 100,
    **kwargs,
) -> dict:
    """
    Wavelet-L1 去噪，ISTA。

    Parameters
    ----------
    noisy    : ndarray (H, W), float64 in [0, 1]
    lam      : 小波系数软阈值（建议 0.03~0.10）
    step     : 梯度步长（0 < step <= 1，step=1 一步即收敛）
    max_iter : 迭代次数（step<1 时迭代有收敛过程）

    Returns
    -------
    dict with keys: denoised, obj_curve, runtime
    """
    t0 = time.time()

    y = noisy.copy()
    u = y.copy()

    obj_curve = []
    for _ in range(max_iter):
        # 梯度步：u - step*(u - y) = (1-step)*u + step*y
        u_grad = (1 - step) * u + step * y

        # 近端步：小波域软阈值
        coeffs, pad, orig_shape = wavedec2(u_grad, level=3)
        coeffs = soft_threshold(coeffs, lam * step)
        u = waverec2(coeffs, pad, orig_shape)

        obj_curve.append(_obj(u, y, lam, pad, orig_shape))

    result = np.clip(u, 0.0, 1.0)
    runtime = time.time() - t0
    return dict(denoised=result, obj_curve=obj_curve, runtime=runtime)
