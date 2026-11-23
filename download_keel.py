"""
Download the 34 KEEL imbalanced datasets used in the experiments into ./data.

    python download_keel.py

Source: KEEL imbalanced data-set repository, https://sci2s.ugr.es/keel/imbalanced.php
(J. Alcala-Fdez et al., J. Multiple-Valued Logic and Soft Computing 17 (2011) 255-287).
"""
import io
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://sci2s.ugr.es/keel/keel-dataset/datasets/imbalanced/"
HEART_FAILURE = "https://archive.ics.uci.edu/static/public/519/heart+failure+clinical+records.zip"
DATASETS = {
    "imb_IRlowerThan9": ["glass1", "ecoli-0_vs_1", "pima", "yeast1", "haberman", "vehicle2", "vehicle1", "vehicle3",
                         "ecoli1", "new-thyroid1", "ecoli2", "glass6", "yeast3", "ecoli3"],
    "imb_IRhigherThan9p1": ["glass-0-1-6_vs_2", "glass2", "yeast-1_vs_7", "glass4", "ecoli4", "abalone9-18",
                            "glass-0-1-6_vs_5", "yeast-1-4-5-8_vs_7", "glass5", "yeast-2_vs_8", "yeast4",
                            "yeast-1-2-8-9_vs_7", "yeast5", "ecoli-0-1-3-7_vs_2-6", "yeast6", "abalone19"],
    "imb_IRhigherThan9p3": ["winequality-red-4", "abalone-17_vs_7-8-9-10", "winequality-white-3_vs_7",
                            "abalone-19_vs_10-11-12-13"],
}


def main(out="data"):
    out = Path(__file__).resolve().parent / out
    out.mkdir(exist_ok=True)
    for part, names in DATASETS.items():
        for name in names:
            target = out / f"{name}.dat"
            if target.exists():
                continue
            with urllib.request.urlopen(f"{BASE}{part}/{name}.zip", timeout=60) as r:
                archive = zipfile.ZipFile(io.BytesIO(r.read()))
            member = next(m for m in archive.namelist() if m.endswith(f"{name}.dat") and "/._" not in m
                          and not Path(m).name.startswith("._"))
            target.write_bytes(archive.read(member))
            print("downloaded", name)
    hf = out / "heart_failure_clinical_records_dataset.csv"        # application dataset (UCI id 519)
    if not hf.exists():
        with urllib.request.urlopen(HEART_FAILURE, timeout=60) as r:
            archive = zipfile.ZipFile(io.BytesIO(r.read()))
        hf.write_bytes(archive.read(next(m for m in archive.namelist() if m.endswith(hf.name))))
        print("downloaded heart failure clinical records")
    print(len(list(out.glob("*.dat"))), "KEEL datasets and the heart-failure application data in", out)


if __name__ == "__main__":
    main()
