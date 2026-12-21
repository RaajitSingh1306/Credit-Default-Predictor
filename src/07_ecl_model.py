"""ecl_model.py - Expected Credit Loss (ECL = PD x LGD x EAD) across the existing LGD grid."""
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd

from src.features import ROOT, load  # noqa: E402

LGD_GRID = (0.5, 0.6, 0.7, 0.8)  # Matches existing LGD grid in cost.py (assumptions, not modelled)


def main():
    d = load()
    te = d[d["split"] == "test"].copy()
    p = pd.read_parquet(ROOT / "data/preds.parquet")
    pt = p[p["split"] == "test"].copy()
    assert len(te) == len(pt) and (te["bad"].values == pt["bad"].values).all()

    ead = te["loan_amnt"].to_numpy(dtype=float)
    pd_cal = pt["p_platt"].to_numpy(dtype=float)
    y = te["bad"].to_numpy(dtype=int)
    total_ead = float(ead.sum())

    grid_rows = []
    for lgd in LGD_GRID:
        ecl = pd_cal * lgd * ead
        realized = y * lgd * ead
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
    te["pd_cal"] = pd_cal
    te["ecl_60"] = pd_cal * ref_lgd * ead
    te["realized_60"] = y * ref_lgd * ead
    te["pd_band"] = pd.qcut(te["pd_cal"], 5, labels=["Q1 (Lowest PD)", "Q2", "Q3", "Q4", "Q5 (Highest PD)"])
    band_rows = []
    for band, g in te.groupby("pd_band", observed=False):
        b_ead = float(g["loan_amnt"].sum())
        band_rows.append(
            {
                "pd_band": str(band),
                "loans": int(len(g)),
                "ead": round(b_ead, 2),
                "mean_pd": round(float(g["pd_cal"].mean()), 4),
                "observed_default_rate": round(float(g["bad"].mean()), 4),
                "ecl_lgd60": round(float(g["ecl_60"].sum()), 2),
                "realized_loss_lgd60": round(float(g["realized_60"].sum()), 2),
            }
        )

    out = {
        "formula": "ECL = PD (Platt-calibrated) * LGD (assumed grid) * EAD (loan_amnt)",
        "test_loans": int(len(te)),
        "total_ead": round(total_ead, 2),
        "lgd_grid": grid_rows,
        "pd_bands_lgd60": band_rows,
    }
    with open(ROOT / "results/ecl_summary.json", "w", encoding="utf-8", newline="") as f:
        json.dump(out, f, indent=2)
    print(grid_df.to_string(index=False))


if __name__ == "__main__":
    main()
