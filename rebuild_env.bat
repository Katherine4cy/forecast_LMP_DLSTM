@echo off
echo ========================================
echo 重建Python虚拟环境 (Python 3.11/3.12)
echo ========================================
echo.

REM 检查Python 3.11或3.12是否存在
echo [1/5] 检查Python版本...
where python3.11 >nul 2>nul
if %errorlevel% equ 0 (
    set PYTHON_CMD=python3.11
    echo 找到 Python 3.11
    goto :found_python
)

where python3.12 >nul 2>nul
if %errorlevel% equ 0 (
    set PYTHON_CMD=python3.12
    echo 找到 Python 3.12
    goto :found_python
)

where py >nul 2>nul
if %errorlevel% equ 0 (
    echo 使用 Python Launcher...
    py -3.11 --version >nul 2>nul
    if %errorlevel% equ 0 (
        set PYTHON_CMD=py -3.11
        echo 找到 Python 3.11
        goto :found_python
    )
    py -3.12 --version >nul 2>nul
    if %errorlevel% equ 0 (
        set PYTHON_CMD=py -3.12
        echo 找到 Python 3.12
        goto :found_python
    )
)

echo.
echo [错误] 未找到Python 3.11或3.12
echo.
echo 请安装Python 3.11或3.12：
echo   https://www.python.org/downloads/
echo.
echo 推荐版本：
echo   - Python 3.11.9 (稳定)
echo   - Python 3.12.3 (稳定)
echo.
pause
exit /b 1

:found_python
%PYTHON_CMD% --version
echo.

echo [2/5] 备份旧环境...
if exist .venv_old (
    echo 删除旧备份...
    rmdir /s /q .venv_old
)
if exist .venv (
    echo 重命名 .venv 为 .venv_old
    move .venv .venv_old
)
echo.

echo [3/5] 创建新虚拟环境...
%PYTHON_CMD% -m venv .venv
if %errorlevel% neq 0 (
    echo [错误] 创建虚拟环境失败
    pause
    exit /b 1
)
echo.

echo [4/5] 安装依赖包...
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo [错误] 安装依赖失败
    pause
    exit /b 1
)
echo.

echo [5/5] 验证安装...
.venv\Scripts\python.exe -c "import torch; print('PyTorch版本:', torch.__version__)"
if %errorlevel% neq 0 (
    echo [警告] PyTorch导入失败，尝试安装CPU版本...
    .venv\Scripts\python.exe -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
    .venv\Scripts\python.exe -c "import torch; print('PyTorch版本:', torch.__version__)"
)
echo.

echo ========================================
echo 环境重建完成！
echo ========================================
echo.
echo 下一步：
echo   1. 激活环境: .venv\Scripts\activate
echo   2. 运行程序: cd src ^&^& python main.py --mode full
echo.
pause
