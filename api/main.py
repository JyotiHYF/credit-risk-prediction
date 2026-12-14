from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

BASE = Path(__file__).parent
art = joblib.load(BASE / "model.pkl")          # saved from the notebook
imputer, model, columns = art["imputer"], art["model"], art["columns"]

LOW, HIGH = 0.15, 0.25                         # risk bands: start values, tune with the precision/recall chart
CATEGORY_PREFIXES = ["home_ownership_", "verification_status_", "purpose_",
                     "initial_list_status_", "application_type_"]
HIDDEN = {"initial_list_status", "application_type"}   # not asked on the page, so not shown as reasons
LABELS = {"loan_amnt": "Loan amount", "term": "Loan term", "emp_length": "Years in job",
          "annual_inc": "Annual income", "dti": "Debt-to-income ratio", "delinq_2yrs": "Late payments (2 yrs)",
          "fico_range_low": "Credit score", "fico_range_high": "Credit score",
          "inq_last_6mths": "Recent credit enquiries", "open_acc": "Open accounts", "pub_rec": "Public records",
          "revol_bal": "Revolving balance", "revol_util": "Revolving credit use", "total_acc": "Total accounts",
          "credit_history_years": "Credit history length", "home_ownership": "Housing",
          "verification_status": "Income verification", "purpose": "Loan purpose",
          "initial_list_status": "Listing type", "application_type": "Application type"}

app = FastAPI(title="Credit Risk Prediction: Clear and Fair")


class Loan(BaseModel):
    loan_amnt: float
    annual_inc: float
    term: int = 36
    home_ownership: str = "RENT"
    verification_status: str = "Not Verified"
    purpose: str = "debt_consolidation"
    # optional: if left empty, the training median is used
    emp_length: Optional[float] = None
    dti: Optional[float] = None
    fico: Optional[float] = None
    delinq_2yrs: Optional[float] = None
    inq_last_6mths: Optional[float] = None
    open_acc: Optional[float] = None
    pub_rec: Optional[float] = None
    revol_bal: Optional[float] = None
    revol_util: Optional[float] = None
    total_acc: Optional[float] = None
    credit_history_years: Optional[float] = None


def build_row(loan: Loan) -> pd.DataFrame:
    row = {c: np.nan for c in columns}
    for c in columns:                               # all one-hot columns start at 0
        if any(c.startswith(p) for p in CATEGORY_PREFIXES):
            row[c] = 0.0
    values = loan.dict()
    fico = values.pop("fico")
    if fico is not None:
        row["fico_range_low"], row["fico_range_high"] = fico, fico + 4
    for name in ["home_ownership", "verification_status", "purpose"]:
        col = f"{name}_{values.pop(name)}"
        if col in row:                              # first category = all zeros (dropped by get_dummies)
            row[col] = 1.0
    for name, v in values.items():
        if name in row and v is not None:
            row[name] = float(v)
    return pd.DataFrame([row], columns=columns)


def group_name(col: str) -> str:
    for p in CATEGORY_PREFIXES:
        if col.startswith(p):
            return p[:-1]
    return col


@app.post("/predict")
def predict(loan: Loan):
    X = build_row(loan)
    Xi = pd.DataFrame(imputer.transform(X), columns=columns)
    p = float(model.predict_proba(Xi)[0, 1])
    contrib = model[0].transform(Xi)[0] * model[-1].coef_[0]     # scaled value x model weight
    grouped = {}
    for col, c in zip(columns, contrib):
        if group_name(col) in HIDDEN:
            continue
        g = LABELS.get(group_name(col), group_name(col))
        grouped[g] = grouped.get(g, 0.0) + float(c)
    top = sorted(grouped.items(), key=lambda kv: abs(kv[1]), reverse=True)[:5]
    band = "Lower risk" if p < LOW else "Medium risk" if p < HIGH else "Higher risk"
    return {"probability": round(p, 4), "band": band,
            "reasons": [{"factor": k, "effect": "raises" if v > 0 else "lowers", "size": round(abs(v), 3)} for k, v in top]}


@app.get("/")
def home():
    return FileResponse(BASE / "static" / "index.html")