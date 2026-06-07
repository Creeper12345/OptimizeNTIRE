"""
wavelet_utils.py — 纯 numpy 实现的 2D Haar 小波变换
用于 wavelet_ista.py 和 wavelet_fista.py，无需 pywavelets。

Haar 小波：低通滤波器 h = [1,1]/sqrt(2)，高通 g = [1,-1]/sqrt(2)
2D 变换 = 先对行做 1D，再对列做 1D（标准张量积结构）。
多级分解：只对 LL 子带递归分解。
"""

import numpy as np


# ─── 1D Haar ───────────────────────────────────────────────

def _haar1d_forward(x: np.ndarray) -> np.ndarray:
    """1D Haar，长度必须为偶数。返回 [low | high]"""
    n = x.shape[-1]
    assert n % 2 == 0
    lo = (x[..., 0::2] + x[..., 1::2]) / np.sqrt(2)
    hi = (x[..., 0::2] - x[..., 1::2]) / np.sqrt(2)
    return np.concatenate([lo, hi], axis=-1)


def _haar1d_inverse(x: np.ndarray) -> np.ndarray:
    """1D Haar 逆变换"""
    n = x.shape[-1]
    half = n // 2
    lo, hi = x[..., :half], x[..., half:]
    out = np.zeros_like(x)
    out[..., 0::2] = (lo + hi) / np.sqrt(2)
    out[..., 1::2] = (lo - hi) / np.sqrt(2)
    return out


# ─── 2D 单级 Haar ──────────────────────────────────────────

def _haar2d_forward_one(img: np.ndarray) -> np.ndarray:
    """单级 2D Haar：对行变换再对列变换"""
    # 沿行（axis=1）
    tmp = _haar1d_forward(img)
    # 沿列（axis=0）：转置 → 变换 → 转置回来
    return _haar1d_forward(tmp.T).T


def _haar2d_inverse_one(c: np.ndarray) -> np.ndarray:
    tmp = _haar2d_inverse_1d_cols(c)
    return _haar1d_inverse(tmp)


def _haar2d_inverse_1d_cols(c: np.ndarray) -> np.ndarray:
    return _haar1d_inverse(c.T).T


# ─── 多级 2D Haar（只对 LL 递归）─────────────────────────

def wavedec2(img: np.ndarray, level: int = 3) -> list:
    """
    多级 2D Haar 分解。
    返回 [LL_level, (LH_level, HL_level, HH_level), ..., (LH_1, HL_1, HH_1)]
    （与 pywt.wavedec2 格式兼容）
    """
    h, w = img.shape
    # 保证尺寸可以整除 2^level
    pad_h = (2 ** level - h % (2 ** level)) % (2 ** level)
    pad_w = (2 ** level - w % (2 ** level)) % (2 ** level)
    a = np.pad(img, ((0, pad_h), (0, pad_w)), mode='reflect')

    coeffs = []
    current = a
    for _ in range(level):
        c = _haar2d_forward_one(current)
        half_h, half_w = current.shape[0] // 2, current.shape[1] // 2
        LL = c[:half_h, :half_w]
        LH = c[:half_h, half_w:]
        HL = c[half_h:, :half_w]
        HH = c[half_h:, half_w:]
        coeffs.append((LH, HL, HH))
        current = LL

    coeffs.append(current)        # LL（最粗层）放最后
    coeffs.reverse()              # [LL, (LH_L, HL_L, HH_L), ..., (LH_1, HL_1, HH_1)]
    return coeffs, (pad_h, pad_w), img.shape


def waverec2(coeffs: list, pad: tuple, orig_shape: tuple) -> np.ndarray:
    """
    多级 2D Haar 重建。
    coeffs: [LL, (LH_L, HL_L, HH_L), ..., (LH_1, HL_1, HH_1)]
    """
    current = coeffs[0]
    for detail in coeffs[1:]:
        LH, HL, HH = detail
        h2, w2 = LH.shape
        # 拼接成 2h×2w 系数矩阵
        top = np.concatenate([current, LH], axis=1)
        bot = np.concatenate([HL,     HH ], axis=1)
        merged = np.concatenate([top, bot], axis=0)
        current = _haar2d_inverse_one(merged)

    pad_h, pad_w = pad
    h, w = orig_shape
    if pad_h > 0:
        current = current[:-pad_h, :]
    if pad_w > 0:
        current = current[:, :-pad_w]
    return current


def soft_threshold(coeffs: list, lam) -> list:
    """
    对 detail 系数做软阈值（不处理 LL 近似系数）。
    lam 可以是标量或与 detail 系数相同形状的数组。
    """
    out = [coeffs[0]]   # LL 不变
    for detail in coeffs[1:]:
        out.append(tuple(
            np.sign(c) * np.maximum(np.abs(c) - lam, 0.0)
            for c in detail
        ))
    return out
