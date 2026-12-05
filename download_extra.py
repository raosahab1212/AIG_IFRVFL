"""
Download additional, larger and harder imbalanced benchmarks into ./data (KEEL .dat format).

    python download_extra.py

* 10 further KEEL imbalanced datasets (larger N or higher IR than the 34 core datasets).
* 5 UCI datasets binarised as in the imbalanced-learn benchmark (Lemaitre et al., JMLR 18 (2017) 1-5):
  satimage (class 4 vs rest), optical_digits (8 vs rest), ozone_level (eighthr, ozone day vs rest),
  car_eval_4 (vgood vs rest), wine_quality (white, quality <= 4 vs rest).
"""
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

KEEL = "https://sci2s.ugr.es/keel/keel-dataset/datasets/imbalanced/"
KEEL_EXTRA = {
    "imb_IRlowerThan9": ["page-blocks0", "segment0"],
    "imb_IRhigherThan9p1": ["vowel0", "yeast-2_vs_4", "shuttle-c0-vs-c4"],
    "imb_IRhigherThan9p3": ["kr-vs-k-zero_vs_eight", "poker-8_vs_6", "winequality-red-8_vs_6",
                            "abalone-20_vs_8-9-10", "kddcup-rootkit-imap_vs_back"],
}
UCI = "https://archive.ics.uci.edu/static/public/"


def fetch_zip(url):
    with urllib.request.urlopen(url, timeout=120) as r:
        return zipfile.ZipFile(io.BytesIO(r.read()))


def write_dat(path, name, X, y):
    """Numeric KEEL .dat file; NaN is written as '?'; y in {positive, negative}."""
    X = np.asarray(X, float)
    lines = [f"@relation {name}"]
    lines += [f"@attribute a{j} real" for j in range(X.shape[1])]
    lines += ["@attribute Class {positive, negative}", f"@inputs {', '.join(f'a{j}' for j in range(X.shape[1]))}",
              "@outputs Class", "@data"]
    for row, lab in zip(X, y):
        lines.append(", ".join("?" if np.isnan(v) else repr(float(v)) for v in row) + f", {lab}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def label(mask):
    return np.where(mask, "positive", "negative")


def uci_datasets():
    z = fetch_zip(UCI + "146/statlog+landsat+satellite.zip")
    sat = pd.concat([pd.read_csv(z.open(f), sep=r"\s+", header=None) for f in ("sat.trn", "sat.tst")])
    yield "satimage", sat.iloc[:, :-1].values, label(sat.iloc[:, -1].values == 4)

    z = fetch_zip(UCI + "80/optical+recognition+of+handwritten+digits.zip")
    opt = pd.concat([pd.read_csv(z.open(f), header=None) for f in ("optdigits.tra", "optdigits.tes")])
    yield "optical_digits", opt.iloc[:, :-1].values, label(opt.iloc[:, -1].values == 8)

    z = fetch_zip(UCI + "172/ozone+level+detection.zip")
    oz = pd.read_csv(z.open("eighthr.data"), header=None, na_values="?")
    yield "ozone_level", oz.iloc[:, 1:-1].values.astype(float), label(oz.iloc[:, -1].values == 1)

    z = fetch_zip(UCI + "19/car+evaluation.zip")
    car = pd.read_csv(z.open("car.data"), header=None)
    Xc = pd.get_dummies(car.iloc[:, :-1].astype(str), dtype=float).values
    yield "car_eval_4", Xc, label(car.iloc[:, -1].values == "vgood")

    z = fetch_zip(UCI + "186/wine+quality.zip")
    wq = pd.read_csv(z.open("winequality-white.csv"), sep=";")
    yield "wine_quality", wq.drop(columns="quality").values, label(wq["quality"].values <= 4)


def main(out="data"):
    out = Path(__file__).resolve().parent / out
    out.mkdir(exist_ok=True)
    for part, names in KEEL_EXTRA.items():
        for name in names:
            target = out / f"{name}.dat"
            if target.exists():
                continue
            archive = fetch_zip(f"{KEEL}{part}/{name}.zip")
            member = next(m for m in archive.namelist() if m.endswith(f"{name}.dat") and not Path(m).name.startswith("._"))
            target.write_bytes(archive.read(member))
            print("downloaded", name)
    for name, X, y in uci_datasets():
        target = out / f"{name}.dat"
        if not target.exists():
            write_dat(target, name, X, y)
            print(f"downloaded {name}: N={len(y)}, minority={int((y == 'positive').sum())}")
    print(len(list(out.glob("*.dat"))), "datasets in", out)


if __name__ == "__main__":
    main()
