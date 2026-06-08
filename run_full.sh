#!/bin/bash
# 完整实验脚本 — 在本地机器上运行（无超时限制）
# 用法：bash run_full.sh
# 预计耗时：5~10 分钟（100 张彩色图，256×256）

set -e
cd "$(dirname "$0")"

echo "=============================="
echo "  图像去噪实验 — 完整版"
echo "  n=100  patch=256×256  RGB"
echo "=============================="
echo ""

# 检查数据
DATA_DIR="data/DIV2K_valid_HR"
if [ ! -d "$DATA_DIR" ]; then
    echo "[错误] 找不到数据目录：$DATA_DIR"
    echo "请先解压数据：unzip data/DIV2K_valid_HR.zip -d data/"
    exit 1
fi

N=$(ls "$DATA_DIR"/*.png 2>/dev/null | wc -l)
echo "[✓] 找到 $N 张图像"

# 1. 定量实验（100 张 patch）
echo "[1/2] 运行定量实验..."
python3 src/run_experiment.py --n_images 100 --patch_size 256 --seed 42

# 2. 全图可视化（3 张代表性图像）
echo ""
echo "[2/2] 生成全图可视化对比..."
python3 src/visualize_fullimage.py

echo ""
echo "全部完成！结果在 results/"
echo "  定量结果: results/metrics.csv, results/summary_table.md"
echo "  图表:     results/bar_charts.png, results/convergence_curves.png"
echo "  全图对比: results/fullimg_case*.png, results/fullimg_zoom*.png"
