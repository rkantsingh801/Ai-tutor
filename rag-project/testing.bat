@echo off
setlocal enabledelayedexpansion

cd /d "%~dp0"

set "VENV_DIR=%~dp0.venv"
if not defined TESTING_HOST set "TESTING_HOST=127.0.0.1"
if not defined TESTING_PORT set "TESTING_PORT=5050"
set "APP_URL=http://%TESTING_HOST%:%TESTING_PORT%"

if not exist "%VENV_DIR%\Scripts\python.exe" (
    echo Creating virtual environment in "%VENV_DIR%"...
    python -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo Failed to create virtual environment. Ensure Python 3.10+ is installed and on PATH.
        pause
        exit /b 1
    )
)

call "%VENV_DIR%\Scripts\activate.bat"

python -c "import flask, pymupdf, easyocr, docx, pptx, openpyxl, xlrd, bs4, faster_whisper" >nul 2>&1
if errorlevel 1 (
    echo Installing testing dependencies from testing\requirements.txt...
    python -m pip install --upgrade pip
    python -m pip install -r testing\requirements.txt
    if errorlevel 1 (
        echo Failed to install dependencies.
        pause
        exit /b 1
    )
)

echo Opening Extraction Performance Tester at %APP_URL%...
start "" "%APP_URL%"

echo Starting testing server...
python testing\testing.py
endlocal
