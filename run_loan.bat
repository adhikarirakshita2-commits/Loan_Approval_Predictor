@echo off
setlocal
title Loan Approval Predictor
rem Always work inside the folder where this file is stored
cd /d "%~dp0"

echo ============================================
echo   LOAN APPROVAL PREDICTOR - launcher
echo ============================================
echo.

if not exist "app.py" goto nofile

rem ---- find Python (try "python", then the "py" launcher) ----
set "PY="
python --version >nul 2>nul && set "PY=python"
if not defined PY (
    py --version >nul 2>nul && set "PY=py"
)
if not defined PY goto nopython

echo Using:
%PY% --version
echo.

echo Checking / installing required libraries.
echo (First time can take a few minutes - please wait)
echo.
%PY% -m pip install -r requirements.txt
if errorlevel 1 goto piperror

rem ---- stop Streamlit from asking for an email address in the terminal ----
set "CRED=%USERPROFILE%\.streamlit\credentials.toml"
if not exist "%CRED%" (
    mkdir "%USERPROFILE%\.streamlit" 2>nul
    > "%CRED%" echo [general]
    >> "%CRED%" echo email = ""
)

echo.
echo Starting the app... your browser will open at http://localhost:8501
echo (Close this window or press Ctrl+C to stop the app)
echo.
%PY% -m streamlit run app.py
if errorlevel 1 goto runerror
goto end

:nofile
echo ERROR: app.py was not found next to this file.
echo Please EXTRACT the zip first (right-click - Extract All),
echo then run run_loan.bat from the extracted folder.
goto end

:nopython
echo ERROR: Python is not installed or not in PATH.
echo 1. Download Python 3.10+ from https://www.python.org/downloads/
echo 2. During installation, TICK "Add python.exe to PATH"
echo 3. Close this window and run run_loan.bat again.
goto end

:piperror
echo.
echo ERROR: Library installation failed.
echo Check your internet connection and try again, or run manually:
echo    python -m pip install -r requirements.txt
goto end

:runerror
echo.
echo The program stopped with an error. Please read the message above.
goto end

:end
echo.
pause
endlocal
