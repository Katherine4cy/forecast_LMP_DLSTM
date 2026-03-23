@echo off
REM ========================================
REM 环境自动配置脚本 - Windows版
REM 适用于O电脑和M电脑
REM ========================================

echo.
echo ========================================
echo    DLMP预测系统 - 环境配置工具
echo ========================================
echo.

REM 检查Python是否安装
python --version >nul 2>&1
if errorlevel 1 (
    echo [错误] 未找到Python，请先安装Python 3.8+
    pause
    exit /b 1
)

echo [1/4] 检测到Python版本:
python --version

REM 删除旧的虚拟环境
if exist .venv (
    echo.
    echo [2/4] 删除旧的虚拟环境...
    rmdir /s /q .venv
    echo       ✓ 旧环境已删除
) else (
    echo.
    echo [2/4] 未发现旧环境，跳过删除
)

REM 创建新的虚拟环境
echo.
echo [3/4] 创建新的虚拟环境...
python -m venv .venv
if errorlevel 1 (
    echo [错误] 虚拟环境创建失败
    pause
    exit /b 1
)
echo       ✓ 虚拟环境创建成功

REM 激活并安装依赖
echo.
echo [4/4] 安装项目依赖包...
echo       (这可能需要几分钟，请耐心等待...)
echo.

call .venv\Scripts\activate.bat

REM 升级pip
python -m pip install --upgrade pip setuptools wheel --quiet

REM 安装核心依赖
echo       正在安装: torch numpy pandas...
python -m pip install torch numpy pandas --quiet

echo       正在安装: matplotlib scikit-learn...
python -m pip install matplotlib scikit-learn --quiet

echo       正在安装: tqdm...
python -m pip install tqdm --quiet

echo.
echo ========================================
echo    ✓ 环境配置完成！
echo ========================================
echo.
echo 已安装的包:
python -m pip list

echo.
echo ========================================
echo 接下来你可以:
echo   1. 生成数据:    python data_input\input_data.py
echo   2. 运行训练:    cd src ^&^& python main.py --mode full
echo.
echo 提示: 每次使用前，先运行 activate.bat 激活环境
echo ========================================
echo.

pause
