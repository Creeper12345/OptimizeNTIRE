"""
tv_chambolle.py — TV 去噪：原始-对偶混合梯度算法（PDHG / Chambolle-Pock）
对应教材 §8.5 原始-对偶混合梯度算法（p.434），书中 p.437 直接推导 TV 去噪。

模型：min_u  (1/2)||u - y||^2 + lam * TV(u)
      TV(u) = sum_{i,j} sqrt((D_h u)^2 + (D_v u)^2)   （各向同性 TV）

标准 Chambolle-Pock 算法（Algorithm 1, Chambolle & Pock 2011）：
  u_bar^0 = u^0,  theta = 1

  [对偶] p^{k+1} = proj_{||.||_2 <= lam}( p^k + sigma * D * u_bar^k )
  [原始] u^{k+1} = (u^k + tau * div(p^{k+1}) + tau * y) / (1 + tau)
  [外推] u_bar^{k+1} = 2*u^{k+1} - u^k

  步长条件：tau * sigma * ||D||^2 <= 1，取 tau=sigma=1/sqrt(8)
  其中 div(p) = D^* p（散度算子 = 梯度算子的伴随的负号，
  即 div = -D^T，所以 D^T = -div，
  u^{k+1} = u^k - tau*D^T p + tau*y)/(1+tau)
           = (u^k + tau*div(p) + tau*y)/(1+tau))

注：无外推步的 Arrow-Hurwicz 方法不能保证收敛；
    外推步（theta=1）是 Chambolle-Pock 收敛的关键。
"""

import numpy as np
import time


def _grad(u: np.ndarray):
    """前向差分梯度 D，返回 (p, q)"""
    p = np.diff(u, axis=0, append=u[-1:, :])   # 垂直方向（零边界）
    q = np.diff(u, axis=1, append=u[:, -1:])   # 水平方向（零边界）
    return p, q


def _div(p: np.ndarray, q: np.ndarray):
    """
    散度 = D 的伴随算子（D^* = -D^T 在连续情形下）
    离散实现：后向差分
    div(p, q)[i,j] = (p[i,j] - p[i-1,j]) + (q[i,j] - q[i,j-1])
    """
    dp = np.diff(p, axis=0, prepend=p[:1, :])
    dp[0,  :] = p[0,  :]
    dp[-1, :] = -p[-2, :]
    dq = np.diff(q, axis=1, prepend=q[:, :1])
    dq[:,  0] = q[:,  0]
    dq[:, -1] = -q[:, -2]
    return dp + dq


def _obj(u, y, lam):
    p, q = _grad(u)
    tv = np.sum(np.sqrt(p ** 2 + q ** 2))
    return 0.5 * np.sum((u - y) ** 2) + lam * tv


def denoise(
    noisy: np.ndarray,
    lam: float = 0.12,
    max_iter: int = 200,
    **kwargs,
) -> dict:
    """
    TV 去噪，Chambolle-Pock（含外推步 theta=1）。

    Parameters
    ----------
    noisy    : ndarray (H, W), float64 in [0, 1]
    lam      : TV 正则化权重（建议 0.08~0.20）
    max_iter : 最大迭代次数

    Returns
    -------
    dict with keys: denoised, obj_curve, runtime
    """
    t0 = time.time()

    y = noisy.copy()
    u = y.copy()
    u_bar = u.copy()
    p = np.zeros_like(u)
    q = np.zeros_like(u)

    # 步长：tau * sigma * ||D||^2 = 1（||D||^2 = 8 for 2D isotropic gradient）
    tau = sigma = 1.0 / np.sqrt(8.0)

    obj_curve = []
    for _ in range(max_iter):
        # [对偶] 用外推后的 u_bar 更新对偶变量，并投影到半径 lam 的球
        dp, dq = _grad(u_bar)
        p_new = p + sigma * dp
        q_new = q + sigma * dq
        norm = np.sqrt(p_new ** 2 + q_new ** 2)
        scale = np.minimum(1.0, lam / np.maximum(norm, 1e-12))
        p = p_new * scale
        q = q_new * scale

        # [原始] prox_{tau*f}(u - tau*D^T p) = (u + tau*div(p) + tau*y) / (1+tau)
        u_prev = u
        u = (u + tau * _div(p, q) + tau * y) / (1.0 + tau)

        # [外推] u_bar = 2*u - u_prev  (theta=1)
        u_bar = 2.0 * u - u_prev

        obj_curve.append(_obj(u, y, lam))

    result = np.clip(u, 0.0, 1.0)
    runtime = time.time() - t0
    return dict(denoised=result, obj_curve=obj_curve, runtime=runtime)
