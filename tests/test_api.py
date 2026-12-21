import math
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import api as credit_app  # noqa: E402

client = TestClient(credit_app.app)

TYPICAL_BODY = {
    "loan_amnt": 12000,
    "annual_inc": 55000,
    "fico_range_low": 690,
    "dti": 18.0,
    "delinq_2yrs": 0,
    "inq_last_6mths": 1,
    "mths_since_last_delinq": None,
    "mths_since_last_record": None,
    "open_acc": 9,
    "pub_rec": 0,
    "revol_bal": 9500,
    "revol_util": 45.0,
    "total_acc": 20,
    "mort_acc": 1,
    "pub_rec_bankruptcies": 0,
    "cr_hist_months": 150,
    "emp_length": "5 years",
    "home_ownership": "RENT",
    "verification_status": "Verified",
    "purpose": "debt_consolidation",
}


def test_root_and_schema():
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "status" in r_root.json()

    r_schema = client.get("/schema")
    assert r_schema.status_code == 200
    data = r_schema.json()
    assert 0.0 < data["cutoff"] < 1.0
    for cat_col, allowed in data["categories"].items():
        assert isinstance(allowed, list) and len(allowed) > 0
        assert "Missing" not in allowed


def test_score_typical_and_cutoff_override():
    r = client.post("/score", json=TYPICAL_BODY)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 < body["pd"] < 1.0
    assert body["decision"] in ("approve", "decline")
    assert len(body["top_drivers"]) == 5
    for d in body["top_drivers"]:
        assert not math.isnan(d["effect_on_pd"])

    r_hi = client.post("/score?cutoff=0.99", json=TYPICAL_BODY)
    assert r_hi.status_code == 200
    assert r_hi.json()["decision"] == "approve"

    r_lo = client.post("/score?cutoff=0.001", json=TYPICAL_BODY)
    assert r_lo.status_code == 200
    assert r_lo.json()["decision"] == "decline"


def test_unseen_category_falls_back_cleanly():
    payload_unseen = dict(
        TYPICAL_BODY,
        emp_length="99 years",
        home_ownership="UNSEEN_HOME",
        verification_status="UNSEEN_VERIF",
        purpose="unseen_purpose",
    )
    x = credit_app.build(payload_unseen)
    for c in credit_app.CAT:
        assert not x[c + "_c"].isna().any(), f"{c}_c should not fall back to NaN"

    r_unseen = client.post("/score", json=payload_unseen)
    assert r_unseen.status_code == 200
    assert 0.0 < r_unseen.json()["pd"] < 1.0

    # emp_length had "Missing" in train, so unseen emp_length must match emp_length=None
    r_emp_unseen = client.post("/score", json=dict(TYPICAL_BODY, emp_length="99 years"))
    r_emp_none = client.post("/score", json=dict(TYPICAL_BODY, emp_length=None))
    assert r_emp_unseen.json()["pd"] == r_emp_none.json()["pd"]


def test_pydantic_and_query_bounds():
    assert client.post("/score", json=dict(TYPICAL_BODY, fico_range_low=250)).status_code == 422
    assert client.post("/score", json=dict(TYPICAL_BODY, fico_range_low=860)).status_code == 422
    assert client.post("/score", json=dict(TYPICAL_BODY, dti=-0.5)).status_code == 422
    assert client.post("/score", json=dict(TYPICAL_BODY, loan_amnt=0)).status_code == 422
    assert client.post("/score", json=dict(TYPICAL_BODY, annual_inc=-100)).status_code == 422
    assert client.post("/score?cutoff=-0.01", json=TYPICAL_BODY).status_code == 422
    assert client.post("/score?cutoff=1.01", json=TYPICAL_BODY).status_code == 422


def test_delinquency_and_record_monotonicity():
    delinq_grid = [None, 96, 60, 36, 24, 6]
    pds_delinq = [
        client.post("/score", json=dict(TYPICAL_BODY, mths_since_last_delinq=v)).json()["pd"]
        for v in delinq_grid
    ]
    for i in range(len(pds_delinq) - 1):
        assert pds_delinq[i] <= pds_delinq[i + 1] + 1e-6, f"PD inversion on delinquency: {list(zip(delinq_grid, pds_delinq))}"

    rec_grid = [None, 100, 60, 24, 6]
    pds_rec = [
        client.post("/score", json=dict(TYPICAL_BODY, mths_since_last_record=v)).json()["pd"]
        for v in rec_grid
    ]
    for i in range(len(pds_rec) - 1):
        assert pds_rec[i] <= pds_rec[i + 1] + 1e-6, f"PD inversion on public record: {list(zip(rec_grid, pds_rec))}"
