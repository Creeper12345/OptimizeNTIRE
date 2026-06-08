"""
wavelet_admm.py — Wavelet-L1 去噪：交替方向乘子法（ADMM）
对应教材 §8.6 交替方向乘子法（正文 p.430，全书 p.446）。

模型：min_u  (1/2)||u - y||^2 + lam * ||Wu||_1
      W 为 Haar 小波变换（正交变换，W^T W = I）

变量分裂：令 z = Wu，问题等价为：
  min_{u,z}  (1/2)||u-y||^2 + lam||z||_1
  s.t.       Wu = z

ADMM 三步迭代：
  u^{k+1} = argmin_u (1/2)||u-y||^2 + (rho/2)||Wu - v||^2,  v = z^k - mu^k/rho
           = (y + rho * W^T v) / (1 + rho)
             ← W 正交故 W^T W = I，闭式解无需 FFT

  z^{k+1} = prox_{(lam/rho)||.||_1}(Wu^{k+1} + mu^k/rho)
           = S_{lam/rho}(Wu^{k+1} + mu^k/rho)   (标量软阈值)

  mu^{k+1} = mu^k + rho * (Wu^{k+1} - z^{k+1})

优点：与 ISTA/FISTA 求解完全相同的目标函数，可直接比较三种算法的收敛速度。
"""

import numpy as np
import time
from .wavelet_utils import wavedec2, waverec2, soft_threshold


def _obj(u, y, lam):
    coeffs, pad, orig_shape = wavedec2(u, level=3)
    l1 = sum(np.sum(np.abs(c)) for detail in coeffs[1:] for c in detail)
    return 0.5 * np.sum((u - y) ** 2) + lam * l1


def _coeff_op(coeffs_a, coeffs_b, alpha, beta):
    """coeffs_out = alpha * coeffs_a + beta * coeffs_b（逐元素）"""
    out = [alpha * coeffs_a[0] + beta * coeffs_b[0]]
    for da, db in zip(coeffs_a[1:], coeffs_b[1:]):
        out.append(tuple(alpha * ca + beta * cb for ca, cb in zip(da, db)))
    return out


def _coeff_zeros_like(coeffs):
    zero = [np.zeros_like(coeffs[0])]
    for detail in coeffs[1:]:
        zero.append(tuple(np.zeros_like(c) for c in detail))
    return zero


def denoise(
    noisy: np.ndarray,
    lam: float = 0.3,
    rho: float = 1.0,
    max_iter: int = 30,
    **kwargs,
) -> dict:
    """
    Wavelet-L1 去噪，ADMM（正交 Haar 小波，闭式 u 更新）。

    Parameters
    ----------
    noisy    : ndarray (H, W), float64 in [0, 1]
    lam      : L1 正则化权重（与 ISTA/FISTA 保持相同以便对比）
    rho      : ADMM 惩罚参数
    max_iter : 最大迭代次数

    Returns
    -------
    dict: denoised, obj_curve, time_curve（每步累计耗时）, runtime
    """
    t0 = time.time()
    y = noisy.copy()
    u = y.copy()

    z_coeffs, pad, orig_shape = wavedec2(y, level=3)
    mu_coeffs = _coeff_zeros_like(z_coeffs)

    obj_curve  = []
    time_curve = []

    for _ in range(max_iter):
        v_coeffs = _coeff_op(z_coeffs, mu_coeffs, 1.0, -1.0 / rho)
        WTv = waverec2(v_coeffs, pad, orig_shape)
        u = (y + rho * WTv) / (1.0 + rho)

        Wu_coeffs, pad, orig_shape = wavedec2(u, level=3)
        arg_coeffs = _coeff_op(Wu_coeffs, mu_coeffs, 1.0, 1.0 / rho)
        z_coeffs = soft_threshold(arg_coeffs, lam / rho)

        Wu_minus_z = _coeff_op(Wu_coeffs, z_coeffs, 1.0, -1.0)
        mu_coeffs = _coeff_op(mu_coeffs, Wu_minus_z, 1.0, rho)

        obj_curve.append(_obj(u, y, lam))
        time_curve.append(time.time() - t0)

    result = np.clip(u, 0.0, 1.0)
    return dict(denoised=result, obj_curve=obj_curve,
                time_curve=time_curve, runtime=time_curve[-1])
