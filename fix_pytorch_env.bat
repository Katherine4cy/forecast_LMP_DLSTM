@echo off
echo ===================================
echo 重建兼容的Python虚拟环境
echo ===================================

echo.
echo 当前问题：Python 3.14.3与PyTorch 2.10.0 DLL不兼容
echo 建议方案：使用Python 3.11或3.12重建虚拟环境
echo.

echo 步骤：
echo 1. 删除现有虚拟环境: rmdir /s /q .venv
echo 2. 安装Python 3.11或3.12
echo 3. 创建新虚拟环境: python -m venv .venv
echo 4. 激活环境: .venv\Scripts\activate
echo 5. 安装依赖: pip install -r requirements.txt
echo.

pause
