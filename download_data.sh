#!/bin/bash
# ============================================================
# DIV2K Validation HR 数据下载脚本
# 用于 NTIRE-style Dn50 图像去噪实验
# ============================================================
set -e

DATA_DIR="$(dirname "$0")/data"
mkdir -p "$DATA_DIR"

# ---- 主数据：DIV2K valid HR (100 张, ~430MB) ----
DIV2K_URL="http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip"
DIV2K_ZIP="$DATA_DIR/DIV2K_valid_HR.zip"
DIV2K_DIR="$DATA_DIR/DIV2K_valid_HR"

if [ -d "$DIV2K_DIR" ] && [ "$(ls -1 "$DIV2K_DIR"/*.png 2>/dev/null | wc -l)" -eq 100 ]; then
    echo "[✓] DIV2K_valid_HR 已存在（100 张），跳过下载。"
else
    echo "[→] 下载 DIV2K_valid_HR (~430MB)..."
    curl -L -o "$DIV2K_ZIP" "$DIV2K_URL" --progress-bar
    echo "[→] 解压中..."
    unzip -q "$DIV2K_ZIP" -d "$DATA_DIR"
    rm "$DIV2K_ZIP"
    echo "[✓] DIV2K_valid_HR 下载完成。"
fi

# ---- 验证 ----
COUNT=$(ls -1 "$DIV2K_DIR"/*.png 2>/dev/null | wc -l)
if [ "$COUNT" -eq 100 ]; then
    echo "[✓] 验证通过：共 $COUNT 张 PNG 图像。"
    echo "[i] 路径：$DIV2K_DIR"
else
    echo "[✗] 验证失败：找到 $COUNT 张图像，预期 100 张。请重新运行。"
    exit 1
fi

echo ""
echo "完成！后续运行实验："
echo "  python src/run_experiment.py"
