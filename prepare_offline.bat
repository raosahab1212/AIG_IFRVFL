@echo off
rem Run once on a computer WITH internet access.  Downloads every Python package the experiments need into
rem the "wheels" folder, so that run_full_offline.bat can install them later without internet.
rem The wheels match this computer's Python version and Windows (64-bit); use the same Python version on the
rem offline machine (check with "python --version").
cd /d "%~dp0"
python --version
python -m pip download -r requirements-lock.txt -d wheels
if errorlevel 1 (echo Download FAILED & exit /b 1)
echo Packages saved in the wheels folder. Copy the whole Code folder (with wheels) to the offline machine.
