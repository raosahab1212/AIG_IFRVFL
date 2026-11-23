# Offline full experiment pipeline

`run_full_offline.bat` runs every experiment of the proposed model AIG-IFRVFL (GIF) without internet access.
Data are read from `Code\data` if it contains the KEEL `.dat` files, otherwise from `..\Imabalance Datasets`.

## One-time setup

* Machine with Python packages already installed (`pip install -r requirements.txt`): nothing else is needed.
* Machine without internet: run `prepare_offline.bat` once on a computer with internet. It saves all packages
  in `Code\wheels`. Copy the whole `Code` folder (with `wheels`) and the data folder to the offline machine; the
  pipeline installs the packages from `wheels` automatically. Use the same Python version on both machines.
* The wheels follow `requirements-lock.txt`, the exact package versions used for every reported result
  (Python 3.13, Windows 64-bit), so results on another machine are produced with the same software.
  `Code\wheels` (27 files, about 240 MB) is already prepared.

Before a long run: plug the machine in and set screen-off and sleep to "Never" in the Windows power settings.

## Run

    run_full_offline.bat quick     smoke test: 4 datasets, 3 folds (about 10 minutes)
    run_full_offline.bat           full experiments

| step | experiment | output |
|---|---|---|
| 1 | unit tests | logs/1.log |
| 2 | main study: proposed model and its 9 ablations, 34 KEEL datasets, 10-fold CV, inner tuning | results/proposed |
| 3 | random label noise 5 / 10 / 20 % for the proposed model and 7 ablations | results/noise_proposed |
| 4 | heart-failure application: all models, the proposed model and the class-balanced baselines | results/application_proposed |
| 5 | parameter sensitivity of the proposed model (ball parameters, temperature, q, trust rounds) and lambda x hidden-unit grids | results/sensitivity_proposed |
| 6 | class-balanced versions of the eight machine-learning baselines (longest step) | results/balanced |
| 7 | minority-only label noise: proposed, proposed + refurbishment, AIG-IFRVFL, CW-RVFL, GE-IFRVFL-CIL | results/noise_minority |
| 8 | paired comparison with all cached models | results/proposed/COMPARISON.md |

Every step resumes where it stopped: if the machine is interrupted, start the script again. Progress:
`logs\pipeline.log` (one line per step) and the log of the current step in `logs`. Quick-mode outputs are
written to folders ending in `_quick` and never mix with the full results.
