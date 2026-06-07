"""
tv_admm.py — TV 去噪：交替方向乘子法（ADMM）
对应教材 §8.6 交替方向乘子法（p.446），书中 p.447 广义 LASSO = TV 去噪。

变量分裂：引入 z = Du，将问题写为：
  min_{u,z}  (1/2)||u - y||^2 + lam * ||z||_{1,2}
  s.t.       z = Du

增广拉格朗日：
  L_rho(u,z,mu) = (1/2)||u-y||^2 + lam*||z||_{1,2}
                  + mu^T(Du - z) + (rho/2)||Du - z||^2

ADMM 三步迭代（书中 p.447）：
  u^{k+1} = (I + rho D^T D)^{-1} (y + rho D^T(z^k - mu^k/rho))
             — 用 FFT 求解，要求 D 使用周期（循环）边界
  z^{k+1} = prox_{(lam/rho)||.||_{1,2}} (Du^{k+1} + mu^k/rho)
             — 各向同性软阈值
  mu^{k+1} = mu^k + rho * (Du^{k+1} - z^{k+1})

边界一致性说明
--------------
FFT 对角化 D^T D 的前提是 D 为循环（周期）卷积矩阵。
因此 _grad / _div 均使用周期边界，与 _build_dtd_eigvals 保持一致，
保证 u 更新的闭式解精确成立，目标函数单调不增。
"""

import numpy as np
import time


# ── 周期边界差分算子（与 FFT 特征值一致）────────────────────

def _grad(u):
    """前向差分 D（周期边界）: (Du)_i = u_{i+1 mod N} - u_i"""
    p = np.roll(u, -1, axis=0) - u   # 垂直
    q = np.roll(u, -1, axis=1) - u   # 水平
    return p, q


def _div(p, q):
    """
    D^T（周期边界）: (D^T p)_i = p_{i-1 mod N} - p_i
    满足 <Du, p> = <u, D^T p>，是 _grad 的伴随算子。
    """
    dp = np.roll(p, 1, axis=0) - p
    dq = np.roll(q, 1, axis=1) - q
    return dp + dq


def _prox_iso(v_p, v_q, threshold):
    """各向同性软阈值（prox of lam * ||.||_{1,2}）"""
    norm = np.sqrt(v_p ** 2 + v_q ** 2)
    scale = np.maximum(0.0, 1.0 - threshold / np.maximum(norm, 1e-12))
    return v_p * scale, v_q * scale


def _obj(u, y, lam):
    p, q = _grad(u)
    tv = np.sum(np.sqrt(p ** 2 + q ** 2))
    return 0.5 * np.sum((u - y) ** 2) + lam * tv


def _build_dtd_eigvals(h, w):
    """
    D^T D 的 FFT 特征值（周期边界，各向同性 2D 差分）
    eigenvalue_{k,l} = (2 - 2cos(2πk/H)) + (2 - 2cos(2πl/W))
    """
    freq_h = 2 * np.pi * np.fft.fftfreq(h)
    freq_w = 2 * np.pi * np.fft.fftfreq(w)
    FH, FW = np.meshgrid(freq_h, freq_w, indexing='ij')
    return (2 - 2 * np.cos(FH)) + (2 - 2 * np.cos(FW))


def denoise(
    noisy: np.ndarray,
    lam: float = 0.12,
    rho: float = 1.0,
    max_iter: int = 40,
    **kwargs,
) -> dict:
    """
    TV 去噪，ADMM（周期边界，与 FFT 求解一致）。

    Parameters
    ----------
    noisy    : ndarray (H, W), float64 in [0, 1]
    lam      : TV 正则化权重
    rho      : ADMM 惩罚参数
    max_iter : 最大迭代次数（默认 40，通常 20~30 步已收敛）
    """
    t0 = time.time()

    y = noisy.copy()
    h, w = y.shape
    u = y.copy()

    z_p = np.zeros_like(u)
    z_q = np.zeros_like(u)
    mu_p = np.zeros_like(u)
    mu_q = np.zeros_like(u)

    dtd_eig = _build_dtd_eigvals(h, w)
    denom = 1.0 + rho * dtd_eig      # (I + rho D^T D) 的 FFT 域特征值

    obj_curve = []
    for _ in range(max_iter):
        # u 更新：(I + rho D^T D) u = y + rho D^T(z - mu/rho)
        rhs = y + rho * _div(z_p - mu_p / rho, z_q - mu_q / rho)
        u = np.real(np.fft.ifft2(np.fft.fft2(rhs) / denom))

        # z 更新：各向同性软阈值
        Du_p, Du_q = _grad(u)
        z_p, z_q = _prox_iso(Du_p + mu_p / rho, Du_q + mu_q / rho, lam / rho)

        # 对偶变量更新（scaled form）
        mu_p += rho * (Du_p - z_p)
        mu_q += rho * (Du_q - z_q)

        obj_curve.append(_obj(u, y, lam))

    result = np.clip(u, 0.0, 1.0)
    runtime = time.time() - t0
    return dict(denoised=result, obj_curve=obj_curve, runtime=runtime)
