@echo off
setlocal

echo ==^> Creating virtual environment (.venv)
python -m venv .venv
if errorlevel 1 goto :fail

echo ==^> Activating .venv
call .venv\Scripts\activate.bat

echo ==^> Upgrading pip
python -m pip install --upgrade pip

echo ==^> Installing dependencies from requirements.txt
pip install -r requirements.txt
if errorlevel 1 goto :fail

echo.
echo ==========================================
echo  Setup complete.
echo.
echo  Start the app:
echo    .venv\Scripts\activate
echo    streamlit run app.py
echo ==========================================
goto :eof

:fail
echo.
echo Setup failed. See the error above.
exit /b 1