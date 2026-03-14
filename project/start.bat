@echo off
setlocal

REM Move to this script's directory.
cd /d "%~dp0"

REM Create virtual environment if missing.
if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment...
  python -m venv .venv
)

echo Activating virtual environment...
call ".venv\Scripts\activate.bat"

echo Installing/validating dependencies...
python -m pip install --upgrade pip
pip install -r requirements.txt

echo Starting Flask server on http://127.0.0.1:5000 ...
start "" "http://127.0.0.1:5000"
cd backend
python app.py

endlocal
