# Classical Optimization Methods for Image Denoising

> 最优化理论课程期末项目  
> 围绕两个研究问题，比较经典优化算法在自然图像去噪任务上的效果

---

## 研究问题

**Q1：哪种正则化项更适合图像去噪？**  
比较三种正则化（固定数据保真项 ½‖u−y‖²）：

| 正则化 | 模型 | 特点 |
|-------|------|------|
| L2 / Tikhonov | ½‖u−y‖² + λ/2‖∇u‖² | 整体平滑，边缘模糊 |
| TV | ½‖u−y‖² + λ TV(u) | 保边缘，分段常数先验 |
| Wavelet-L1 | ½‖u−y‖² + λ‖Wu‖₁ | 稀疏先验，适合纹理 |

**Q2：同一模型用不同求解器，效率如何？**  
- TV 模型：PDHG（§8.5）vs ADMM（§8.6）  
- Wavelet-L1 模型：ISTA（§8.1）vs FISTA（§8.2，Nesterov 加速）vs ADMM（§8.6）  
- 正确对比维度：**目标函数值 vs 实际耗时**（obj vs wall-clock time）

---

## 实验设置

| 项目 | 说明 |
|------|------|
| 数据集 | DIV2K validation HR（Agustsson & Timofte, CVPR Workshops 2017）|
| 图像数 | 100 张，2K 分辨率 RGB 原始图像 |
| 评测方式 | 每张随机裁 256×256 patch，seed=42 |
| 噪声模型 | y = x + n，n ~ N(0, σ²)，σ = 50/255（NTIRE 2025 Dn50 设定）|
| 评价指标 | PSNR（dB）、SSIM、Runtime（ms）|

参考文献：Sun et al., "NTIRE 2025 Image Denoising Challenge Report," CVPR Workshops 2025, arXiv:2504.12276.

---

## 实现方法

| 方法 | 正则化 | 求解器 | 教材章节 |
|------|--------|--------|---------|
| Gaussian Filter | — | 高斯平滑（非优化对照）| — |
| Tikhonov | L2 | FFT 闭式解 | §3 优化建模 |
| TV-PDHG | TV | Chambolle-Pock 原始-对偶（§8.5）| 正文 p.418 |
| TV-ADMM | TV | ADMM，z=Du 分裂（§8.6）| 正文 p.430 |
| Wavelet-ISTA | Wavelet-L1 | 近似点梯度法，O(1/k)（§8.1）| — |
| Wavelet-FISTA | Wavelet-L1 | Nesterov 加速，O(1/k²)（§8.2）| 正文 p.359 |
| Wavelet-ADMM | Wavelet-L1 | ADMM，z=Wu 分裂，闭式 u 更新（§8.6）| 正文 p.430 |

所有算法均为**纯 numpy 实现**，不依赖 scikit-image、pywavelets、scipy。

---

## 主要结果（100 张 DIV2K HR，256×256 patch，σ=50/255）

| 方法 | Avg PSNR (dB) | Avg SSIM | Runtime |
|------|--------------|---------|---------|
| Noisy | 15.16 | 0.174 | — |
| Gaussian | 23.97 | 0.578 | 25 ms |
| Tikhonov | 21.49 | 0.367 | 6 ms |
| **TV-PDHG** | **24.27** | **0.596** | **49 ms** |
| TV-ADMM | 24.21 | 0.594 | 129 ms |
| Wavelet-ISTA | 22.84 | 0.487 | 93 ms |
| Wavelet-FISTA | 22.84 | 0.487 | 97 ms |
| Wavelet-ADMM | 22.84 | 0.487 | 109 ms |

**结论 Q1：** TV 正则双指标最优；Tikhonov SSIM 极低（0.367）揭示 L2 正则的结构保留局限  
**结论 Q2a：** TV-PDHG 与 TV-ADMM 数值等价，PDHG 快 2.6×  
**结论 Q2b：** 三种 Wavelet-L1 求解器最终 PSNR 相同；FISTA per-step 开销与 ISTA 相当，obj vs time 中 FISTA 确实更快（Nesterov 加速有效）

NTIRE 2025 深度学习冠军约 29.84 dB，差距 ~5.6 dB 量化了传统方法与深度方法的边界。

---

## 项目结构

```
.
├── data/                        # 数据集（不入 git，需自行下载）
│   └── DIV2K_valid_HR/          # 解压后的图像目录（100 张 PNG）
├── src/
│   ├── dataset.py               # 读图、裁 patch、归一化
│   ├── noise.py                 # 添加高斯白噪声
│   ├── metrics.py               # PSNR、SSIM（纯 numpy，支持大图 FFT 加速）
│   ├── run_experiment.py        # 主流程入口（patch 定量评估）
│   ├── visualize_fullimage.py   # 全图去噪 + 可视化
│   └── algorithms/
│       ├── gaussian.py          # 高斯滤波
│       ├── tikhonov.py          # Tikhonov/L2（FFT 闭式解）
│       ├── tv_chambolle.py      # TV-PDHG（Chambolle-Pock）
│       ├── tv_admm.py           # TV-ADMM（周期边界 FFT）
│       ├── wavelet_utils.py     # 纯 numpy Haar 小波变换
│       ├── wavelet_ista.py      # Wavelet-ISTA（含 time_curve）
│       ├── wavelet_fista.py     # Wavelet-FISTA（含 time_curve）
│       └── wavelet_admm.py      # Wavelet-ADMM（闭式 u 更新）
├── results/                     # 实验结果（不入 git，运行后生成）
├── report_v2.html               # 最终实验报告（单文件，内嵌图片）
├── run_full.sh                  # 完整实验脚本
└── README.md
```

---

## 快速开始

### 1. 准备数据

```bash
unzip DIV2K_valid_HR.zip -d data/
```

### 2. 安装依赖

```bash
pip install numpy matplotlib pandas pillow
```

> 所有算法均为纯 numpy 实现，无需 scikit-image、pywavelets、scipy。

### 3. 运行实验

```bash
# 完整实验（100 张，约 3-5 分钟）
bash run_full.sh

# 或单独运行
python src/run_experiment.py --n_images 100 --patch_size 256 --seed 42

# 全图可视化（约 20 分钟）
python src/visualize_fullimage.py

# 快速验证
python src/run_experiment.py --n_images 5 --patch_size 128
```

---

## 参考文献

- Sun et al., "The Tenth NTIRE 2025 Image Denoising Challenge Report," *CVPR Workshops 2025*, arXiv:2504.12276
- Agustsson & Timofte, "NTIRE 2017 Challenge on Single Image Super-Resolution," *CVPR Workshops 2017*
- Chambolle & Pock, "A first-order primal-dual algorithm for convex problems," *JMIV* 2011
- Beck & Teboulle, "A fast iterative shrinkage-thresholding algorithm," *SIAM J. Imaging Sci.* 2009
- Boyd et al., "Distributed optimization and statistical learning via the ADMM," *Found. Trends ML* 2011
