@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul 2>nul
title Information Theory Lab
pushd "%~dp0"
if not exist "app.py" goto nofolder

set "VENV=.venv"
set "VENVPY=%VENV%\Scripts\python.exe"
set "STAMP=%VENV%\.requirements-installed"

py -3 --version >nul 2>nul
if not errorlevel 1 goto havepy
python --version >nul 2>nul
if not errorlevel 1 goto havepython
goto nopython

:havepy
set "BOOT=py -3"
goto venv
:havepython
set "BOOT=python"

:venv
if exist "%VENVPY%" goto packages
echo Creating the virtual environment (first run only)...
%BOOT% -m venv "%VENV%"
if errorlevel 1 goto venvfail
if not exist "%VENVPY%" goto venvfail

:packages
if not exist "%STAMP%" goto install
"%VENVPY%" -c "import streamlit" >nul 2>nul
if errorlevel 1 goto install
goto launch

:install
echo Installing the required packages (first run only, needs internet)...
"%VENVPY%" -m pip install --upgrade pip >nul 2>nul
"%VENVPY%" -m pip install -r requirements.txt
if errorlevel 1 goto pipfail
> "%STAMP%" echo installed

:launch
echo.
echo Starting the dashboard. The browser opens by itself.
echo Close this window or press Ctrl+C to stop it.
echo.
"%VENVPY%" -m streamlit run app.py
if errorlevel 1 goto runfail
popd
exit /b 0

:nopython
echo.
echo Python was not found on this computer.
echo   1. Install Python 3.10 or newer from https://www.python.org/downloads/windows/
echo   2. In the installer, tick "Add python.exe to PATH".
echo   3. Run this file again.
echo.
pause
popd
exit /b 1

:nofolder
echo.
echo This file must stay in the project folder, next to app.py.
echo Copy it back into the folder that holds app.py and run it again.
echo.
pause
popd
exit /b 1

:venvfail
echo.
echo The virtual environment could not be created in this folder.
echo Check that you can write to this folder, then run the file again.
echo If it keeps failing, delete the ".venv" folder first.
echo.
pause
popd
exit /b 1

:pipfail
echo.
echo The required packages could not be installed.
echo Check the internet connection, then run this file again.
echo If it keeps failing, delete the ".venv" folder and run the file again.
echo.
pause
popd
exit /b 1

:runfail
echo.
echo The dashboard stopped with an error. The message above says what went wrong.
echo.
pause
popd
exit /b 1
