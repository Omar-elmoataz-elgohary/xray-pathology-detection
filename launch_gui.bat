@echo off
cd /d "%~dp0"
echo Starting Multi-Node X-Ray Fracture Diagnostic Suite...

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" app.py
) else if exist "venv\Scripts\python.exe" (
    "venv\Scripts\python.exe" app.py
) else (
    echo [INFO] Local .venv not found in "%~dp0" - trying system Python...
    python app.py
)

if errorlevel 1 (
    echo.
    echo [ERROR] Launch failed. Create .venv in this folder first if packages are not installed globally.
)
pause
