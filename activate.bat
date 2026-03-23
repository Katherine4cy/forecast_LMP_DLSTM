@echo off
REM ========================================
REM 快速激活虚拟环境
REM ========================================

if not exist .venv (
    echo [错误] 虚拟环境不存在！
    echo 请先运行: setup_env.bat
    pause
    exit /b 1
)

echo 激活虚拟环境...
call .venv\Scripts\activate.bat

echo.
echo ========================================
echo ✓ 环境已激活！当前Python:
python --version
echo.
echo 你现在可以运行:
echo   - python data_input\input_data.py   (生成数据)
echo   - cd src ^&^& python main.py          (运行训练)
echo ========================================
echo.
