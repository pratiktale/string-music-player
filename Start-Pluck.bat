@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto run
echo First launch: creating a private Python environment for Pluck.
echo The next step downloads the packages in requirements.txt.
where py >nul 2>nul
if errorlevel 1 goto standard
for %%v in (3.12 3.11 3.10) do (
  py -%%v -c "import sys" >nul 2>nul
  if not errorlevel 1 (
    py -%%v -m venv .venv
    if errorlevel 1 goto failed
    goto run
  )
)
:standard
python -m venv .venv
if errorlevel 1 goto failed
:run
if exist ".venv\pluck-ready" goto play
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
echo ready > ".venv\pluck-ready"
:play
".venv\Scripts\python.exe" pluck.py
if errorlevel 1 goto failed
exit /b 0
:failed
echo Check that Python 3.12 is installed and allow camera access.
pause
exit /b 1
