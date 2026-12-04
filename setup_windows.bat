@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo METT local application setup
echo ============================================================

set "CONDA_EXE="
for /f "delims=" %%I in ('where conda.exe 2^>nul') do if not defined CONDA_EXE set "CONDA_EXE=%%I"
if not defined CONDA_EXE if exist "%USERPROFILE%\miniforge3\Scripts\conda.exe" set "CONDA_EXE=%USERPROFILE%\miniforge3\Scripts\conda.exe"
if not defined CONDA_EXE if exist "%USERPROFILE%\Miniforge3\Scripts\conda.exe" set "CONDA_EXE=%USERPROFILE%\Miniforge3\Scripts\conda.exe"
if not defined CONDA_EXE if exist "%LOCALAPPDATA%\miniforge3\Scripts\conda.exe" set "CONDA_EXE=%LOCALAPPDATA%\miniforge3\Scripts\conda.exe"
if not defined CONDA_EXE if exist "%LOCALAPPDATA%\Miniforge3\Scripts\conda.exe" set "CONDA_EXE=%LOCALAPPDATA%\Miniforge3\Scripts\conda.exe"
if not defined CONDA_EXE if exist "%ProgramData%\miniforge3\Scripts\conda.exe" set "CONDA_EXE=%ProgramData%\miniforge3\Scripts\conda.exe"
if not defined CONDA_EXE if exist "%ProgramData%\Miniforge3\Scripts\conda.exe" set "CONDA_EXE=%ProgramData%\Miniforge3\Scripts\conda.exe"
if not defined CONDA_EXE goto :no_conda

echo Using Conda: %CONDA_EXE%

echo [1/3] Creating or updating the mett-app environment...
"%CONDA_EXE%" env list | findstr /B /C:"mett-app " >nul 2>&1
if errorlevel 1 (
    "%CONDA_EXE%" env create --file environment-app.yml
) else (
    "%CONDA_EXE%" env update --name mett-app --file environment-app.yml --prune
)
if errorlevel 1 goto :failed

echo [2/3] Selecting the PyTorch build...
nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo No NVIDIA GPU was detected. Installing the CPU build.
    "%CONDA_EXE%" run --name mett-app python -m pip install --upgrade torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
    set "CHECK_OPTION="
) else (
    echo NVIDIA GPU detected. Installing the CUDA 12.8 build.
    "%CONDA_EXE%" run --name mett-app python -m pip install --upgrade torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
    set "CHECK_OPTION=--require-cuda"
)
if errorlevel 1 goto :failed

echo [3/3] Checking the installation...
"%CONDA_EXE%" run --name mett-app python python\check_install.py %CHECK_OPTION%
if errorlevel 1 goto :failed

echo.
echo Setup completed successfully.
echo Double-click run_mett_windows.bat to start METT.
pause
exit /b 0

:no_conda
echo.
echo [ERROR] Miniforge was not found in the standard installation locations.
echo Install Miniforge, reopen this folder, and run this file again.
echo If Miniforge is already installed in a custom folder, open Miniforge Prompt,
echo move to this project folder, and run setup_windows.bat there.
echo https://github.com/conda-forge/miniforge
pause
exit /b 1

:failed
echo.
echo [ERROR] Setup did not complete. Copy this window's messages when reporting the problem.
pause
exit /b 1
