"""Compute Expected Credit Loss (ECL = PD x LGD x EAD) across the assumed LGD grid.

Inputs:
    data/cohort.parquet (via src.features.load)
    data/preds.parquet

Outputs:
    results/ecl_summary.csv
    results/ecl_summary.json
"""
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd

from src.features import ROOT, load  # noqa: E402

LGD_GRID = (0.5, 0.6, 0.7, 0.8)  # Matches existing LGD grid in cost.py (assumptions, not modelled)


def main():
    df = load()
    test_df = df[df["split"] == "test"].copy()
    preds_df = pd.read_parquet(ROOT / "data/preds.parquet")
    test_preds = preds_df[preds_df["split"] == "test"].copy()
    assert len(test_df) == len(test_preds) and (test_df["bad"].values == test_preds["bad"].values).all()

    ead = test_df["loan_amnt"].to_numpy(dtype=float)
    pd_calibrated = test_preds["p_platt"].to_numpy(dtype=float)
    y_true = test_df["bad"].to_numpy(dtype=int)
    total_ead = float(ead.sum())

    grid_rows = []
    for lgd in LGD_GRID:
        ecl = pd_calibrated * lgd * ead
        realized = y_true * lgd * ead
        grid_rows.append(
            {
                "lgd_assumed": lgd,
                "total_ead": round(total_ead, 2),
                "expected_credit_loss": round(float(ecl.sum()), 2),
                "ecl_rate_pct": round(100.0 * float(ecl.sum()) / total_ead, 3),
                "realized_loss": round(float(realized.sum()), 2),
                "realized_loss_rate_pct": round(100.0 * float(realized.sum()) / total_ead, 3),
                "ecl_to_realized_ratio": round(float(ecl.sum() / realized.sum()), 4),
            }
        )
    grid_df = pd.DataFrame(grid_rows)
    grid_df.to_csv(ROOT / "results/ecl_summary.csv", index=False)

    # Risk-band breakdown at reference LGD=0.60
    ref_lgd = 0.6
    test_df["pd_cal"] = pd_calibrated
    test_df["ecl_60"] = pd_calibrated * ref_lgd * ead
    test_df["realized_60"] = y_true * ref_lgd * ead
    test_df["pd_band"] = pd.qcut(
        test_df["pd_cal"],
        5,
        labels=["Q1 (Lowest PD)", "Q2", "Q3", "Q4", "Q5 (Highest PD)"],
    )
    band_rows = []
    for band, group in test_df.groupby("pd_band", observed=False):
        band_ead = float(group["loan_amnt"].sum())
        band_rows.append(
            {
                "pd_band": str(band),
                "loans": int(len(group)),
                "ead": round(band_ead, 2),
                "mean_pd": round(float(group["pd_cal"].mean()), 4),
                "observed_default_rate": round(float(group["bad"].mean()), 4),
                "ecl_lgd60": round(float(group["ecl_60"].sum()), 2),
                "realized_loss_lgd60": round(float(group["realized_60"].sum()), 2),
            }
        )

    summary = {
        "formula": "ECL = PD (Platt-calibrated) * LGD (assumed grid) * EAD (loan_amnt)",
        "test_loans": int(len(test_df)),
        "total_ead": round(total_ead, 2),
        "lgd_grid": grid_rows,
        "pd_bands_lgd60": band_rows,
    }
    with open(ROOT / "results/ecl_summary.json", "w", encoding="utf-8", newline="") as file_handle:
        json.dump(summary, file_handle, indent=2)
    print(grid_df.to_string(index=False))


if __name__ == "__main__":
    main()
