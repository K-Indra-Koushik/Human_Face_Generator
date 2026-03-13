@echo off
REM Setup script for DCGAN Face Generation Project (Windows)

echo ====================================
echo DCGAN Face Generation - Setup
echo ====================================
echo.

REM Check Python installation
echo [1/5] Checking Python installation...
python --version >nul 2>&1
if errorlevel 1 (
    echo Error: Python is not installed or not in PATH
    echo Please install Python 3.8 or higher from https://www.python.org/
    pause
    exit /b 1
)
python --version
echo.

REM Create virtual environment (optional but recommended)
echo [2/5] Do you want to create a virtual environment? (y/n)
set /p create_venv=
if /i "%create_venv%"=="y" (
    echo Creating virtual environment...
    python -m venv venv
    echo Virtual environment created!
    echo Activating virtual environment...
    call venv\Scripts\activate.bat
    echo.
)

REM Install dependencies
echo [3/5] Installing dependencies...
pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 (
    echo Error: Failed to install dependencies
    pause
    exit /b 1
)
echo Dependencies installed successfully!
echo.

REM Create necessary directories
echo [4/5] Creating project directories...
if not exist "dataset" mkdir dataset
if not exist "checkpoints" mkdir checkpoints
if not exist "outputs" mkdir outputs
if not exist "logs" mkdir logs
echo Directories created!
echo.

REM Test model architecture
echo [5/5] Testing model architecture...
python test_models.py
if errorlevel 1 (
    echo Warning: Model tests failed. Please check the errors above.
) else (
    echo Model tests passed!
)
echo.

echo ====================================
echo Setup Complete!
echo ====================================
echo.
echo Next Steps:
echo 1. Download the CelebA dataset (see DATASET_INSTRUCTIONS.md)
echo 2. Place dataset in './dataset/' folder
echo 3. Run: python train.py
echo.
echo For more information, see README.md
echo.
pause
