"""Data drift monitoring with Evidently (works with old and new API)."""
from pathlib import Path

import pandas as pd
from scipy.stats import ks_2samp

DATA = Path("data/creditcard.csv")
OUT = Path("reports")
SEED = 42
N = 5000
SHIFTS = {"V4": 1.0, "V10": -1.5, "V14": -2.0, "V17": -1.5}  # in std units


def load():
    df = pd.read_csv(DATA).drop(columns=["Time", "Class"], errors="ignore")
    return df


def make_batches(df):
    reference = df.sample(N, random_state=SEED)
    rest = df.drop(reference.index)
    baseline = rest.sample(N, random_state=SEED + 1)
    shifted = rest.sample(N, random_state=SEED + 2).copy()
    shifted["Amount"] = shifted["Amount"] * 3
    for col, k in SHIFTS.items():
        shifted[col] = shifted[col] + k * df[col].std()
    return reference, baseline, shifted


def ks_summary(ref, cur, alpha=0.05):
    drifted = [c for c in ref.columns if ks_2samp(ref[c], cur[c]).pvalue < alpha]
    return drifted


def save_report(ref, cur, path):
    try:  # newer Evidently (0.7+)
        from evidently import DataDefinition, Dataset, Report
        from evidently.presets import DataDriftPreset

        dd = DataDefinition(numerical_columns=list(ref.columns))
        ref_ds = Dataset.from_pandas(ref, data_definition=dd)
        cur_ds = Dataset.from_pandas(cur, data_definition=dd)
        snap = Report([DataDriftPreset()]).run(cur_ds, ref_ds)
        snap.save_html(str(path))
    except ImportError:  # older Evidently
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report

        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=ref, current_data=cur)
        report.save_html(str(path))


def main():
    OUT.mkdir(exist_ok=True)
    df = load()
    reference, baseline, shifted = make_batches(df)
    for name, cur in [("baseline", baseline), ("shifted", shifted)]:
        drifted = ks_summary(reference, cur)
        path = OUT / f"drift_{name}.html"
        save_report(reference, cur, path)
        pct = 100 * len(drifted) / reference.shape[1]
        print(f"[{name}] drifted columns (KS test): "
              f"{len(drifted)}/{reference.shape[1]} ({pct:.0f}%) -> {path}")
        print(f"          flagged: {drifted}")


if __name__ == "__main__":
    main()
