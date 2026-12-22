"""Streamlit UI client for the Credit PD FastAPI scoring service.

Inputs:
    Running FastAPI server at $API_URL (default http://127.0.0.1:8000)

Outputs:
    Interactive probability-of-default scoring interface.
"""
import os

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000").rstrip("/")
NOT_PROVIDED = "(not provided)"

st.set_page_config(page_title="Credit PD scorer", layout="centered")
st.title("Credit PD scorer")
st.caption("Research demo: Lending Club 36-month loans, 2012-2015 issues. Not a lending decision tool.")

try:
    schema = requests.get(f"{API_URL}/schema", timeout=5).json()
except Exception:
    st.error("API not reachable. In another terminal run: python -m uvicorn app.api:app")
    st.stop()

categories = schema["categories"]


def pick_category(label, key):
    selected = st.selectbox(label, [NOT_PROVIDED] + categories[key])
    return None if selected == NOT_PROVIDED else selected


col_left, col_right = st.columns(2)
with col_left:
    loan_amnt = st.number_input("Loan amount (USD)", 1000, 40000, 12000, step=500)
    annual_inc = st.number_input("Annual income (USD)", 1000, 10000000, 55000, step=1000)
    fico = st.number_input("FICO (low end of range)", 600, 850, 690)
    dti = st.number_input("Debt-to-income (%)", 0.0, 100.0, 18.0)
    revol_util = st.number_input("Revolving utilisation (%)", 0.0, 200.0, 45.0)
    revol_bal = st.number_input("Revolving balance (USD)", 0, 2000000, 9500)
    inq = st.number_input("Inquiries, last 6 months", 0, 10, 1)
    cr_years = st.number_input("Credit history (years)", 0.0, 80.0, 12.5)
with col_right:
    open_acc = st.number_input("Open accounts", 0, 80, 9)
    total_acc = st.number_input("Total accounts", 0, 150, 20)
    mort_acc = st.number_input("Mortgage accounts", 0, 30, 1)
    delinq_2yrs = st.number_input("Delinquencies, last 2 years", 0, 30, 0)
    pub_rec = st.number_input("Public records", 0, 20, 0)
    pub_bk = st.number_input("Public-record bankruptcies", 0, 10, 0)
    emp_length = pick_category("Employment length", "emp_length")
    home = pick_category("Home ownership", "home_ownership")
    verif = pick_category("Income verification", "verification_status")
    purpose = pick_category("Loan purpose", "purpose")

has_delinq = st.checkbox("Has a past delinquency on file")
mths_since_delinq = st.number_input("Months since last delinquency", 0, 200, 36) if has_delinq else None
has_rec = st.checkbox("Has a public record on file")
mths_since_rec = st.number_input("Months since last public record", 0, 200, 60) if has_rec else None
cutoff = st.number_input(
    "Approve if calibrated PD is at or below",
    0.0,
    1.0,
    float(schema["cutoff"]),
    step=0.005,
    format="%.3f",
)
assumptions = schema["assumptions"]
st.caption(
    f"Default cutoff comes from assumed margin {assumptions['margin']:.0%} "
    f"and loss given default {assumptions['lgd']:.0%} on the 2015 validation slice."
)

if st.button("Score", type="primary"):
    payload = {
        "loan_amnt": loan_amnt,
        "annual_inc": annual_inc,
        "fico_range_low": fico,
        "dti": dti,
        "delinq_2yrs": delinq_2yrs,
        "inq_last_6mths": inq,
        "mths_since_last_delinq": mths_since_delinq,
        "mths_since_last_record": mths_since_rec,
        "open_acc": open_acc,
        "pub_rec": pub_rec,
        "revol_bal": revol_bal,
        "revol_util": revol_util,
        "total_acc": total_acc,
        "mort_acc": mort_acc,
        "pub_rec_bankruptcies": pub_bk,
        "cr_hist_months": cr_years * 12,
        "emp_length": emp_length,
        "home_ownership": home,
        "verification_status": verif,
        "purpose": purpose,
    }
    response = requests.post(f"{API_URL}/score", json=payload, params={"cutoff": cutoff}, timeout=30)
    if response.status_code != 200:
        st.error(response.text)
    else:
        result = response.json()
        st.metric("Calibrated probability of default", f"{result['pd']:.1%}")
        banner_fn = st.success if result["decision"] == "approve" else st.error
        banner_fn(f"{result['decision'].upper()} at cutoff {result['cutoff']:.3f}")
        st.write("Largest single-feature effects on PD (occlusion vs a reference profile):")
        st.table(
            [
                {"feature": driver["feature"], "effect on PD": f"{driver['effect_on_pd']:+.3f}"}
                for driver in result["top_drivers"]
            ]
        )
        st.caption(result["note"])
