#!/bin/bash
# ========================================
# 环境自动配置脚本 - Linux/Mac版
# 适用于跨平台开发
# ========================================

echo ""
echo "========================================"
echo "   DLMP预测系统 - 环境配置工具"
echo "========================================"
echo ""

# 检查Python
if ! command -v python3 &> /dev/null; then
    echo "[错误] 未找到Python3，请先安装Python 3.8+"
    exit 1
fi

echo "[1/4] 检测到Python版本:"
python3 --version

# 删除旧环境
if [ -d ".venv" ]; then
    echo ""
    echo "[2/4] 删除旧的虚拟环境..."
    rm -rf .venv
    echo "      ✓ 旧环境已删除"
else
    echo ""
    echo "[2/4] 未发现旧环境，跳过删除"
fi

# 创建新环境
echo ""
echo "[3/4] 创建新的虚拟环境..."
python3 -m venv .venv
if [ $? -ne 0 ]; then
    echo "[错误] 虚拟环境创建失败"
    exit 1
fi
echo "      ✓ 虚拟环境创建成功"

# 激活并安装依赖
echo ""
echo "[4/4] 安装项目依赖包..."
echo "      (这可能需要几分钟，请耐心等待...)"
echo ""

source .venv/bin/activate

# 升级pip
python -m pip install --upgrade pip setuptools wheel --quiet

# 安装核心依赖
echo "      正在安装: torch numpy pandas..."
python -m pip install torch numpy pandas --quiet

echo "      正在安装: matplotlib scikit-learn..."
python -m pip install matplotlib scikit-learn --quiet

echo "      正在安装: tqdm..."
python -m pip install tqdm --quiet

echo ""
echo "========================================"
echo "   ✓ 环境配置完成！"
echo "========================================"
echo ""
echo "已安装的包:"
python -m pip list

echo ""
echo "========================================"
echo "接下来你可以:"
echo "  1. 生成数据:    python data_input/input_data.py"
echo "  2. 运行训练:    cd src && python main.py --mode full"
echo ""
echo "提示: 每次使用前，先运行 source .venv/bin/activate"
echo "========================================"
echo ""
