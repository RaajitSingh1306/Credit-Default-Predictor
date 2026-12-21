import os, requests, streamlit as st

API = os.environ.get("API_URL", "http://127.0.0.1:8000").rstrip("/")
st.set_page_config(page_title="Credit PD scorer", layout="centered")
st.title("Credit PD scorer")
st.caption("Research demo: Lending Club 36-month loans, 2012-2015 issues. Not a lending decision tool.")

try:
    sch = requests.get(API + "/schema", timeout=5).json()
except Exception:
    st.error("API not reachable. In another terminal run: python -m uvicorn app.api:app")
    st.stop()
cats = sch["categories"]
NP = "(not provided)"

def pick(label, key):
    v = st.selectbox(label, [NP] + cats[key])
    return None if v == NP else v

c1, c2 = st.columns(2)
with c1:
    loan_amnt = st.number_input("Loan amount (USD)", 1000, 40000, 12000, step=500)
    annual_inc = st.number_input("Annual income (USD)", 1000, 10000000, 55000, step=1000)
    fico = st.number_input("FICO (low end of range)", 600, 850, 690)
    dti = st.number_input("Debt-to-income (%)", 0.0, 100.0, 18.0)
    revol_util = st.number_input("Revolving utilisation (%)", 0.0, 200.0, 45.0)
    revol_bal = st.number_input("Revolving balance (USD)", 0, 2000000, 9500)
    inq = st.number_input("Inquiries, last 6 months", 0, 10, 1)
    cr_years = st.number_input("Credit history (years)", 0.0, 80.0, 12.5)
with c2:
    open_acc = st.number_input("Open accounts", 0, 80, 9)
    total_acc = st.number_input("Total accounts", 0, 150, 20)
    mort_acc = st.number_input("Mortgage accounts", 0, 30, 1)
    delinq_2yrs = st.number_input("Delinquencies, last 2 years", 0, 30, 0)
    pub_rec = st.number_input("Public records", 0, 20, 0)
    pub_bk = st.number_input("Public-record bankruptcies", 0, 10, 0)
    emp_length = pick("Employment length", "emp_length")
    home = pick("Home ownership", "home_ownership")
    verif = pick("Income verification", "verification_status")
    purpose = pick("Loan purpose", "purpose")

has_delinq = st.checkbox("Has a past delinquency on file")
m_delinq = st.number_input("Months since last delinquency", 0, 200, 36) if has_delinq else None
has_rec = st.checkbox("Has a public record on file")
m_rec = st.number_input("Months since last public record", 0, 200, 60) if has_rec else None
cutoff = st.number_input("Approve if calibrated PD is at or below", 0.0, 1.0, float(sch["cutoff"]), step=0.005, format="%.3f")
a = sch["assumptions"]
st.caption(f"Default cutoff comes from assumed margin {a['margin']:.0%} and loss given default {a['lgd']:.0%} on the 2015 validation slice.")

if st.button("Score", type="primary"):
    body = dict(loan_amnt=loan_amnt, annual_inc=annual_inc, fico_range_low=fico, dti=dti, delinq_2yrs=delinq_2yrs,
                inq_last_6mths=inq, mths_since_last_delinq=m_delinq, mths_since_last_record=m_rec, open_acc=open_acc,
                pub_rec=pub_rec, revol_bal=revol_bal, revol_util=revol_util, total_acc=total_acc, mort_acc=mort_acc,
                pub_rec_bankruptcies=pub_bk, cr_hist_months=cr_years * 12, emp_length=emp_length,
                home_ownership=home, verification_status=verif, purpose=purpose)
    r = requests.post(API + "/score", json=body, params={"cutoff": cutoff}, timeout=30)
    if r.status_code != 200:
        st.error(r.text)
    else:
        j = r.json()
        st.metric("Calibrated probability of default", f"{j['pd']:.1%}")
        (st.success if j["decision"] == "approve" else st.error)(j["decision"].upper() + f" at cutoff {j['cutoff']:.3f}")
        st.write("Largest single-feature effects on PD (occlusion vs a reference profile):")
        st.table([{"feature": x["feature"], "effect on PD": f"{x['effect_on_pd']:+.3f}"} for x in j["top_drivers"]])
        st.caption(j["note"])
