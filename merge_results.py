"""
Merge the per-dataset results of a split run (one CI job per dataset) into the result folders.

    python merge_results.py <artifacts dir> [results dir]

<artifacts dir>/main-<dataset>/main_results.csv and <artifacts dir>/noise-<dataset>/main_results.csv are
concatenated.  Written (all under [results dir], default "results"):
    all_main/main_results.csv     every model of the main study
    all_noise/main_results.csv    every model and noise condition
    proposed, main                main study split into the proposed models and all other models
    noise_proposed, noise         random-flip noise split the same way
    noise_minority                minority-only noise, all models
The split folders are the inputs of compare_proposed.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from run_experiments import CANDIDATE_MODELS


def gather(art, prefix):
    files = sorted(art.glob(f"{prefix}-*/main_results.csv"))
    if not files:
        return None
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    print(f"{prefix}: {len(files)} datasets, {len(df)} rows, {(df.error.fillna('') != '').sum()} errors")
    return df


def write(df, folder):
    folder.mkdir(parents=True, exist_ok=True)
    df.to_csv(folder / "main_results.csv", index=False)


def main(art, out="results"):
    art, out = Path(art), Path(out)
    proposed = set(CANDIDATE_MODELS)
    main_df = gather(art, "main")
    if main_df is not None:
        write(main_df, out / "all_main")
        write(main_df[main_df.model.isin(proposed)], out / "proposed")
        write(main_df[~main_df.model.isin(proposed)], out / "main")
    noise_df = gather(art, "noise")
    if noise_df is not None:
        write(noise_df, out / "all_noise")
        random = noise_df[noise_df.scheme.isin(["clean", "random"])]
        write(random[random.model.isin(proposed)], out / "noise_proposed")
        write(random[~random.model.isin(proposed)], out / "noise")
        minority = noise_df[noise_df.scheme.isin(["clean", "minority"])]
        if (minority.scheme == "minority").any():
            write(minority, out / "noise_minority")


if __name__ == "__main__":
    main(*sys.argv[1:])
