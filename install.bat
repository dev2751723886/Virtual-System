@echo off
cd /d "%~dp0"
echo 正在安装依赖...
"C:\Program Files\Python312\python.exe" -m pip install -r requirements.txt
echo.
echo 安装完成！双击 run.bat 启动程序。
pause
