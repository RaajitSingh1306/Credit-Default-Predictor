"""FastAPI scoring service for the calibrated Credit PD model.

Inputs:
    models/credit_pd.joblib

Outputs:
    HTTP endpoints: GET /, GET /schema, POST /score?cutoff=...
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
from typing import Annotated

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Query
from pydantic import BaseModel, Field

ART = joblib.load(Path(__file__).resolve().parents[1] / "models" / "credit_pd.joblib")
MODEL = ART["model"]
PLATT = ART["platt"]
FEATS = ART["feats"]
NUM = ART["num"]
CAT = ART["cat"]
MAPS = ART["cat_maps"]
REF = ART["ref"]
CUTOFF = ART["cutoff"]
ENCODED_CAT_COLS = [f"{col}_c" for col in CAT]

app = FastAPI(title="Credit PD scoring")


class Application(BaseModel):
    loan_amnt: float = Field(gt=0)
    annual_inc: float = Field(gt=0)
    fico_range_low: float = Field(ge=300, le=850)
    dti: float | None = Field(default=None, ge=0)
    delinq_2yrs: float | None = Field(default=None, ge=0)
    inq_last_6mths: float | None = Field(default=None, ge=0)
    mths_since_last_delinq: float | None = Field(default=None, ge=0)
    mths_since_last_record: float | None = Field(default=None, ge=0)
    open_acc: float | None = Field(default=None, ge=0)
    pub_rec: float | None = Field(default=None, ge=0)
    revol_bal: float | None = Field(default=None, ge=0)
    revol_util: float | None = Field(default=None, ge=0)
    total_acc: float | None = Field(default=None, ge=0)
    mort_acc: float | None = Field(default=None, ge=0)
    pub_rec_bankruptcies: float | None = Field(default=None, ge=0)
    cr_hist_months: float | None = Field(default=None, ge=0)
    emp_length: str | None = None
    home_ownership: str | None = None
    verification_status: str | None = None
    purpose: str | None = None


def _encode_recency(val):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return 0.0
    return float(1.0 / (1.0 + max(float(val), 0.0)))


def build(payload):
    row = {}
    for feat in NUM:
        if feat == "delinq_recency":
            row[feat] = _encode_recency(payload.get("mths_since_last_delinq"))
        elif feat == "record_recency":
            row[feat] = _encode_recency(payload.get("mths_since_last_record"))
        elif feat == "loan_to_inc":
            row[feat] = float(payload["loan_amnt"]) / float(payload["annual_inc"])
        else:
            val = payload.get(feat)
            row[feat] = np.nan if val is None else float(val)
    if "mths_since_last_delinq" in NUM:
        val = payload.get("mths_since_last_delinq")
        row["mths_since_last_delinq"] = np.nan if val is None else float(val)
    if "mths_since_last_record" in NUM:
        val = payload.get("mths_since_last_record")
        row["mths_since_last_record"] = np.nan if val is None else float(val)
    row["loan_to_inc"] = float(payload["loan_amnt"]) / float(payload["annual_inc"])
    if not (0 <= row["dti"] <= 100):
        row["dti"] = np.nan
    for col in CAT:
        val = payload.get(col)
        fallback = MAPS[col].get("Missing", REF[f"{col}_c"])
        key = "Missing" if val is None else val
        row[f"{col}_c"] = float(MAPS[col].get(key, fallback))
    return pd.DataFrame([row])[FEATS].astype(float)


def calibrated(df):
    raw_probs = np.clip(MODEL.predict_proba(df)[:, 1], 1e-6, 1 - 1e-6)
    logits = np.log(raw_probs / (1 - raw_probs)).reshape(-1, 1)
    return PLATT.predict_proba(logits)[:, 1]


@app.get("/")
def root():
    return {"status": "Credit PD API is running"}


@app.get("/schema")
def schema():
    return {
        "categories": {col: [key for key in MAPS[col] if key != "Missing"] for col in CAT},
        "cutoff": CUTOFF,
        "assumptions": ART["cutoff_assumptions"],
        "versions": ART["versions"],
    }


@app.post("/score")
def score(application: Application, cutoff: Annotated[float | None, Query(ge=0.0, le=1.0)] = None):
    features_row = build(application.model_dump())
    occluded_rows = pd.concat([features_row] * len(FEATS), ignore_index=True)
    for idx, feat in enumerate(FEATS):
        occluded_rows.loc[idx, feat] = REF[feat]
    all_probs = calibrated(pd.concat([features_row, occluded_rows], ignore_index=True))
    pd_score = float(all_probs[0])
    deltas = pd_score - all_probs[1:]
    active_cutoff = CUTOFF if cutoff is None else cutoff
    top_indices = np.argsort(-np.abs(deltas))[:5]
    return {
        "pd": round(pd_score, 4),
        "decision": "approve" if pd_score <= active_cutoff else "decline",
        "cutoff": active_cutoff,
        "assumptions": ART["cutoff_assumptions"],
        "top_drivers": [
            {
                "feature": FEATS[idx][:-2] if FEATS[idx] in ENCODED_CAT_COLS else FEATS[idx],
                "effect_on_pd": round(float(deltas[idx]), 4),
            }
            for idx in top_indices
        ],
        "note": "Drivers are single-feature occlusion vs a reference profile: train median, most common category, and 0 recency for delinquency/public-record fields (positive raises PD). Not SHAP and not adverse-action reasons.",
    }
