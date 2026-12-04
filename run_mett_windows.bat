@echo off
setlocal
cd /d "%~dp0"

set "CONDA_EXE="
for /f "delims=" %%I in ('where conda.exe 2^>nul') do if not defined CONDA_EXE set "CONDA_EXE=%%I"
if not defined CONDA_EXE if exist "%USERPROFILE%\miniforge3\Scripts\conda.exe" set "CONDA_EXE=%USERPROFILE%\miniforge3\Scripts\conda.exe"
if not defined CONDA_EXE if exist "%USERPROFILE%\Miniforge3\Scripts\conda.exe" set "CONDA_EXE=%USERPROFILE%\Miniforge3\Scripts\conda.exe"
if not defined CONDA_EXE if exist "%LOCALAPPDATA%\miniforge3\Scripts\conda.exe" set "CONDA_EXE=%LOCALAPPDATA%\miniforge3\Scripts\conda.exe"
if not defined CONDA_EXE if exist "%LOCALAPPDATA%\Miniforge3\Scripts\conda.exe" set "CONDA_EXE=%LOCALAPPDATA%\Miniforge3\Scripts\conda.exe"
if not defined CONDA_EXE if exist "%ProgramData%\miniforge3\Scripts\conda.exe" set "CONDA_EXE=%ProgramData%\miniforge3\Scripts\conda.exe"
if not defined CONDA_EXE if exist "%ProgramData%\Miniforge3\Scripts\conda.exe" set "CONDA_EXE=%ProgramData%\Miniforge3\Scripts\conda.exe"
if not defined CONDA_EXE (
    echo [ERROR] Miniforge was not found. Run setup_windows.bat first.
    pause
    exit /b 1
)

"%CONDA_EXE%" run --name mett-app python python\check_install.py
if errorlevel 1 (
    echo [ERROR] The METT environment is not ready. Run setup_windows.bat again.
    pause
    exit /b 1
)

echo Starting METT at http://localhost:8501
echo Keep this window open while using the application.
echo Press Ctrl+C in this window to stop the application.

rem Open the browser separately so Streamlit never shows its first-run email prompt.
start "" /b powershell.exe -NoProfile -WindowStyle Hidden -Command "Start-Sleep -Seconds 5; Start-Process 'http://localhost:8501'"
"%CONDA_EXE%" run --name mett-app streamlit run python\streamlit_app.py ^
    --server.headless=true --server.showEmailPrompt=false ^
    --browser.gatherUsageStats=false --server.address=localhost --server.port=8501

if errorlevel 1 (
    echo.
    echo [ERROR] METT stopped unexpectedly. Copy this window's messages when reporting the problem.
    pause
)
