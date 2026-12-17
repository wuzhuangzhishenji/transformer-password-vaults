@echo off
setlocal
chcp 65001 >nul
title DTE Demo
echo [1/4] 演示已启动，正在检查项目文件...
set "rc=1"
pushd "%~dp0" || goto :badpath
if not exist ".venv\Scripts\python.exe" goto :incomplete
if not exist "scripts\replay_dte.py" goto :incomplete
echo [2/4] 正在加载 PyTorch，首次启动可能需要十几秒，请稍候...
".venv\Scripts\python.exe" -u -X utf8 "scripts\replay_dte.py"
set "rc=%errorlevel%"
if not "%rc%"=="0" echo 演示未完成，请查看上方的错误信息。
goto :leave
:incomplete
echo 未找到项目的 Python 环境或演示脚本。请在“毕业论文\本地口令库生成实验”文件夹内双击 DTE_demo.cmd，不能只复制启动文件。
echo 当前目录 %CD%
:leave
popd
goto :finish
:badpath
echo 无法打开演示所在文件夹，请检查文件位置。
:finish
if /i "%~1"=="--no-pause" exit /b %rc%
echo.
echo 按任意键关闭此窗口。
pause >nul
exit /b %rc%
