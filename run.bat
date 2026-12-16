@echo off
setlocal EnableExtensions
title QSwin Explorer
cd /d "%~dp0"
set "PYTHONIOENCODING=utf-8"

echo.
echo   QSwin Explorer
echo   ==============
echo.

rem ---- 1. must be run from the extracted folder, not from inside the zip
if not exist "backend\app.py" goto :notextracted

rem ---- options:  --trained  --random  --lan   (default: checkpoints where present, random elsewhere)
set "QSWIN_USE_RANDOM_WEIGHTS="
set "QSWIN_WEIGHTS="
set "HOST="
for %%a in (%*) do (
  if /i "%%~a"=="--trained" set "QSWIN_WEIGHTS=trained"
  if /i "%%~a"=="--random" set "QSWIN_WEIGHTS=random"
  if /i "%%~a"=="--lan" set "HOST=0.0.0.0"
)

rem ---- 2. already installed? go straight to starting the server
if exist ".venv\installed.ok" if exist ".venv\Scripts\python.exe" goto :run

rem ---- 3. find a 64-bit Python 3.9+ (normal installs, the py launcher, Anaconda, Miniconda)
set "PY="
set "CHECK=import sys; assert sys.version_info >= (3, 9) and sys.maxsize > 2**32"
for %%c in ("py -3" "python" "python3") do (
  if not defined PY (
    %%~c -c "%CHECK%" >nul 2>&1 && set "PY=%%~c"
  )
)
for %%p in (
  "%CONDA_PREFIX%\python.exe"
  "%USERPROFILE%\anaconda3\python.exe"
  "%USERPROFILE%\miniconda3\python.exe"
  "%USERPROFILE%\Anaconda3\python.exe"
  "%LOCALAPPDATA%\anaconda3\python.exe"
  "%LOCALAPPDATA%\miniconda3\python.exe"
  "%LOCALAPPDATA%\Continuum\anaconda3\python.exe"
  "%ProgramData%\anaconda3\python.exe"
  "%ProgramData%\miniconda3\python.exe"
  "%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
  "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
  "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
  "%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
) do (
  if not defined PY if exist "%%~p" (
    "%%~p" -c "%CHECK%" >nul 2>&1 && set "PY="%%~p""
  )
)
if not defined PY goto :nopython
echo   Using Python: %PY%
rem Anaconda keeps its SSL and other DLLs in Library\bin; without it on PATH pip fails inside a venv.
set "PYDIR="
for /f "delims=" %%d in ('call %PY% -c "import sys, os; print(os.path.dirname(sys.executable))"') do set "PYDIR=%%d"

if defined PYDIR if exist "%PYDIR%\Library\bin" set "PATH=%PYDIR%\Library\bin;%PYDIR%;%PATH%"

rem ---- 4. create a private environment and install the dependencies (first run only)
if exist ".venv" rmdir /s /q ".venv"
echo   First run: installing Flask and PyTorch into .venv (a few minutes)...
echo.
%PY% -m venv .venv
if errorlevel 1 goto :venvfail
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r backend\requirements.txt
if errorlevel 1 goto :pipfail
echo ok> ".venv\installed.ok"
if defined PYDIR echo %PYDIR%> ".venv\pydir.txt"

:run
if not defined PYDIR if exist ".venv\pydir.txt" set /p PYDIR=<".venv\pydir.txt"
if defined PYDIR if exist "%PYDIR%\Library\bin" set "PATH=%PYDIR%\Library\bin;%PYDIR%;%PATH%"
echo.
echo   Starting the server. Your browser opens http://127.0.0.1:5000 in a few seconds.
echo   If the page doesn't load yet, wait a moment and refresh.
echo   Keep this window open while you use the app. Close it (or press Ctrl+C) to stop.
echo.
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "Start-Sleep -Seconds 7; Start-Process 'http://127.0.0.1:5000'"
cd backend
"..\.venv\Scripts\python.exe" app.py
echo.
echo   The server stopped. If there is an error above, send it to Claude.
goto :end

:notextracted
echo   This file was started from inside the zip, or the project folder is incomplete.
echo   Right-click qswin-explorer.zip, choose "Extract All...", open the extracted
echo   qswin-visualizer folder and double-click run.bat there.
goto :end

:nopython
echo   Couldn't find Python 3.9 or newer (64-bit).
echo.
echo   If you use Anaconda: open "Anaconda Prompt" from the Start menu, then run
echo       cd /d "%~dp0"
echo       run.bat
echo.
echo   Otherwise install Python from https://www.python.org/downloads/ and tick
echo   "Add python.exe to PATH" during setup, then run this file again.
goto :end

:venvfail
echo.
echo   Creating the .venv environment failed (see the message above).
echo   Alternative with Anaconda: open "Anaconda Prompt" and run
echo       cd /d "%~dp0backend"
echo       pip install -r requirements.txt
echo       python app.py
if exist ".venv" rmdir /s /q ".venv"
goto :end

:pipfail
echo.
echo   Installing the dependencies failed (see the message above).
echo   Check your internet connection and run this file again.
if exist ".venv" rmdir /s /q ".venv"
goto :end

:end
echo.
pause
endlocal
