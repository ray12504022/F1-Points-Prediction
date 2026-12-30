@echo off
setlocal
cd /d "%~dp0"
set "PYTHON=python"
where py >nul 2>nul
if not errorlevel 1 set "PYTHON=py -3"
if exist ".venv\Scripts\python.exe" set "PYTHON=.venv\Scripts\python.exe"
%PYTHON% main.py --open
if errorlevel 1 (
    echo.
    echo Check Python installation and run this command in the project folder:
    echo %PYTHON% -m pip install -r requirements.txt
    echo.
    echo To see the saved report without Python, open output\index.html
    pause
)
endlocal
