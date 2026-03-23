# Visual C++ 运行时库安装指南

## 问题原因
PyTorch需要Microsoft Visual C++ Redistributable才能正常运行。

## 解决步骤

1. 下载并安装最新版本的 Visual C++ Redistributable：
   https://aka.ms/vs/17/release/vc_redist.x64.exe

2. 运行安装程序，选择"修复"或"安装"

3. 重启命令行，重新测试：
   .venv\Scripts\python.exe -c "import torch; print(torch.__version__)"

## 如果仍然失败，使用方案B
