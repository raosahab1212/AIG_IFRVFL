@echo off
rem Full offline experiment pipeline for the proposed model AIG-IFRVFL (GIF).  No internet is needed.
rem Usage:  run_full_offline.bat          full experiments (10-fold CV, 34 KEEL datasets + heart failure)
rem         run_full_offline.bat quick    smoke test (4 datasets, 3 folds, a few minutes)
rem Every step resumes where it stopped: if the run is interrupted, start the script again.
setlocal
cd /d "%~dp0"
set DATA=..\Imabalance Datasets
if exist "data\*.dat" set DATA=data
set MODE=cv10
set APPMODE=full
set SUFFIX=
if /i "%1"=="quick" (set MODE=quick& set APPMODE=quick& set SUFFIX=_quick)
set PROPOSED=AIG-IFRVFL (GIF),AIG GIF - iteration,AIG GIF + refurbishment,AIG GIF q=2 (Pythagorean),AIG GIF q=3 (Fermatean),AIG GIF - hesitation,AIG GIF - LOO trust,AIG GIF entropy hesitation,AIG GIF + entropy damping,AIG-IFRVFL (LOO)
set NOISE_MODELS=AIG-IFRVFL (GIF),AIG GIF - iteration,AIG GIF + refurbishment,AIG GIF q=2 (Pythagorean),AIG GIF q=3 (Fermatean),AIG GIF - hesitation,AIG GIF - LOO trust,AIG GIF + entropy damping
set MINORITY_MODELS=AIG-IFRVFL (GIF),AIG GIF + refurbishment,AIG-IFRVFL (tuned),CW-RVFL,GE-IFRVFL-CIL
set BALANCED=LR (balanced),SVM-RBF (balanced),RF (balanced),Extra Trees (balanced),AdaBoost (balanced),XGBoost (balanced),LightGBM (balanced),CatBoost (balanced)
if not exist logs mkdir logs
set LOG=logs\pipeline%SUFFIX%.log
echo [%date% %time%] pipeline start, mode %MODE%, data "%DATA%" >> %LOG%

rem ---- 0. environment: with a wheels folder, always install the pinned versions (no internet needed; pip does
rem      nothing when they are already installed and replaces any other version)
if exist wheels (
  echo [%time%] checking the pinned package versions from the local wheels folder
  python -m pip install --no-index --find-links wheels -r requirements-lock.txt > logs\0_install.log 2>&1
)
python -c "import numpy, scipy, sklearn, pandas, imblearn, joblib, matplotlib, tabulate, xgboost, lightgbm, catboost" 2>nul
if errorlevel 1 (echo Python packages are missing - see logs\0_install.log, or run prepare_offline.bat once on a computer with internet & exit /b 1)
if not exist "%DATA%" (echo Data folder "%DATA%" not found & exit /b 1)

call :step 1 "unit tests" python test_aig_ifrvfl.py || exit /b 1
call :step 2 "main study: proposed model and ablations" python run_experiments.py --mode %MODE% --models "%PROPOSED%" --data "%DATA%" --out results/proposed%SUFFIX% || exit /b 1
call :step 3 "label noise (random flips): proposed model and ablations" python run_noise.py --mode %MODE% --models "%NOISE_MODELS%" --noise "0,0.05,0.1,0.2" --schemes random --data "%DATA%" --out results/noise_proposed%SUFFIX% || exit /b 1
call :step 4 "heart-failure application: all models + proposed + balanced baselines" python run_application.py --mode %APPMODE% --candidate --balanced --data "%DATA%" --out results/application_proposed%SUFFIX% || exit /b 1
call :step 5 "parameter sensitivity of the proposed model" python run_sensitivity.py --mode %APPMODE% --variant "AIG-IFRVFL (GIF)" --data "%DATA%" --out results/sensitivity_proposed%SUFFIX% || exit /b 1
call :step 6 "class-balanced machine-learning baselines (longest step)" python run_experiments.py --mode %MODE% --balanced --models "%BALANCED%" --data "%DATA%" --out results/balanced%SUFFIX% || exit /b 1
call :step 7 "minority-only label noise" python run_noise.py --mode %MODE% --models "%MINORITY_MODELS%" --noise "0,0.05,0.1,0.2" --schemes minority --data "%DATA%" --out results/noise_minority%SUFFIX% || exit /b 1
if "%MODE%"=="cv10" (
  call :step 8 "comparison report results/proposed/COMPARISON.md" python compare_proposed.py || exit /b 1
) else (
  echo [%time%] 8 comparison report: skipped in quick mode
)
echo [%date% %time%] pipeline finished >> %LOG%
echo [%time%] all steps finished. Results are in the results folder; logs in the logs folder.
endlocal
exit /b 0

:step
rem %1 number, %2 description, the rest is the command
set N=%~1
set DESC=%~2
shift & shift
set CMD=
:collect
if "%~1"=="" goto run
set CMD=%CMD% %1
shift
goto collect
:run
echo [%time%] %N%/8 %DESC%
echo [%date% %time%] step %N% start: %DESC% >> %LOG%
%CMD% > logs\%N%%SUFFIX%.log 2>&1
if errorlevel 1 (
  echo Step %N% FAILED - see logs\%N%%SUFFIX%.log
  echo [%date% %time%] step %N% FAILED >> %LOG%
  exit /b 1
)
echo [%date% %time%] step %N% done >> %LOG%
exit /b 0
