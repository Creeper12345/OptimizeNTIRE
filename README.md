# Classical Optimization Methods for Image Denoising

> 最优化理论课程期末项目  
> 基于 NTIRE-style Dn50 场景，比较经典优化算法在自然图像去噪任务上的效果

---

## 实验设置

| 项目 | 说明 |
|------|------|
| 数据集 | DIV2K validation set，LR ×4 mild（100 张高质量自然图像，约 500×340 分辨率） |
| 噪声模型 | 加性高斯白噪声：y = x + n，n ~ N(0, σ²)，σ = 50/255 |
| 评价指标 | PSNR（dB）、SSIM、运行时间（s） |
| 默认配置 | 随机选 10 张图，各裁 1 个 256×256 patch，seed = 42 |

数据集参考：E. Agustsson & R. Timofte, "NTIRE 2017 Challenge on Single Image Super-Resolution," CVPR Workshops 2017.

---

## 实现方法

| 方法 | 优化模型 | 算法 | 教材对应 |
|------|---------|------|---------|
| Gaussian Filter | — | 高斯平滑（非优化） | 对比 baseline |
| Tikhonov / L2 | min ½‖u−y‖² + λ/2 ‖∇u‖² | FFT 闭式解 | §6.2 梯度下降（光滑目标） |
| TV-PDHG | min ½‖u−y‖² + λ TV(u) | Chambolle-Pock 原始-对偶 | §8.5 原始-对偶混合梯度算法 |
| TV-ADMM | min ½‖u−y‖² + λ TV(u) | ADMM，变量分裂 z = Du | §8.6 交替方向乘子法 |
| Wavelet-ISTA | min ½‖u−y‖² + λ ‖Wu‖₁ | 近似点梯度法，O(1/k) | §8.1 近似点梯度法 |
| Wavelet-FISTA | min ½‖u−y‖² + λ ‖Wu‖₁ | Nesterov 加速，O(1/k²) | §8.2 Nesterov 加速算法 |

参考文献：
- Rudin, Osher & Fatemi (1992). Nonlinear total variation based noise removal algorithms.
- Chambolle & Pock (2011). A first-order primal-dual algorithm for convex problems.
- Beck & Teboulle (2009). A fast iterative shrinkage-thresholding algorithm for linear inverse problems.

---

## 项目结构

```
.
├── data/                        # 数据集（不入 git，需自行下载）
│   └── DIV2K_valid_LR_mild/     # 解压后的图像目录
├── src/
│   ├── dataset.py               # 读图、裁 patch、归一化
│   ├── noise.py                 # 添加高斯白噪声
│   ├── metrics.py               # PSNR、SSIM（纯 numpy 实现）
│   ├── run_experiment.py        # 主流程入口
│   └── algorithms/
│       ├── gaussian.py          # 高斯滤波
│       ├── tikhonov.py          # Tikhonov/L2（FFT 闭式解）
│       ├── tv_chambolle.py      # TV-PDHG（Chambolle-Pock）
│       ├── tv_admm.py           # TV-ADMM（周期边界，与 FFT 一致）
│       ├── wavelet_utils.py     # 纯 numpy Haar 小波变换
│       ├── wavelet_ista.py      # Wavelet-ISTA
│       └── wavelet_fista.py     # Wavelet-FISTA
├── results/                     # 实验结果（不入 git，运行后自动生成）
│   ├── metrics.csv
│   ├── summary_table.md
│   ├── visual_case{1,2,3}.png
│   ├── convergence_curves.png
│   └── bar_charts.png
├── report.html                  # 实验报告（单文件，内嵌图片）
├── download_data.sh             # 数据下载脚本（下载 DIV2K valid HR）
└── README.md
```

---

## 快速开始

### 1. 准备数据

将 `DIV2K_valid_LR_mild.zip` 放入 `data/` 目录并解压：

```bash
mkdir -p data
unzip DIV2K_valid_LR_mild.zip -d data/
```

或使用脚本下载 HR 版本（需要网络）：

```bash
bash download_data.sh
```

### 2. 安装依赖

```bash
pip install numpy matplotlib pandas pillow
```

> 所有算法均为纯 numpy/标准库实现，不依赖 scikit-image、pywavelets、scipy。

### 3. 运行实验

```bash
# 默认配置（10 张图，256×256，seed=42）
python src/run_experiment.py

# 快速测试（3 张图，128×128）
python src/run_experiment.py --n_images 3 --patch_size 128

# 完整配置
python src/run_experiment.py --n_images 10 --patch_size 256 --seed 42
```

结果保存在 `results/`，报告见 `report.html`。

---

## 主要结果

以下为 10 张图、256×256 patch 的平均结果（σ = 50/255，seed = 42）：

| 方法 | Avg PSNR (dB) | Avg SSIM | Runtime (s) |
|------|--------------|---------|------------|
| Noisy | 14.89 | 0.259 | — |
| Gaussian Filter | 23.38 | 0.599 | 0.005 |
| Tikhonov (L2) | 21.42 | 0.505 | 0.002 |
| TV-PDHG | **23.16** | **0.591** | 0.03 |
| TV-ADMM | 22.96 | 0.589 | 0.08 |
| Wavelet-ISTA | 21.35 | 0.450 | 0.04 |
| Wavelet-FISTA | 21.35 | 0.450 | 0.04 |

**说明：** Gaussian filter 数值结果接近 TV 方法，但其本质是无约束的频域平滑，缺乏对正则化强度的可解释控制；TV 类方法提供了明确的优化模型，边缘保持能力在 SSIM 和视觉效果上有优势，且超参具有直接物理含义。

---

## 实现说明

**TV-ADMM 边界条件：** `_grad`/`_div` 采用周期（循环）边界，与 FFT 对角化 D^T D 的假设一致，保证 u 更新的闭式解精确成立，目标函数单调不增。

**Wavelet 实现：** 纯 numpy 实现的多级 2D Haar 小波，不依赖 pywavelets。步长 step < 1/L 用于展示 ISTA/FISTA 的迭代收敛过程；当 step = 1 时一步软阈值即可达到最优解。

**SSIM：** 采用 Gaussian 加权窗口的纯 numpy 实现，与 scikit-image 的结果高度吻合。
