"""Rank discharged patients by 30-day readmission risk and plan follow-up calls."""
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

DATA_URL = ("https://archive.ics.uci.edu/static/public/296/"
            "diabetes+130-us+hospitals+for+years+1999-2008.zip")
CACHE = Path("data/diabetes.zip")
DIED_OR_HOSPICE = [11, 13, 14, 19, 20, 21]

NUMERIC = {
    "number_inpatient": "Hospital stays in the past year",
    "number_emergency": "Emergency visits in the past year",
    "number_outpatient": "Outpatient visits in the past year",
    "time_in_hospital": "Length of stay",
    "num_medications": "Number of medicines",
    "num_lab_procedures": "Number of lab tests",
    "num_procedures": "Number of procedures",
    "number_diagnoses": "Number of diagnoses",
    "age_mid": "Age",
}
CATEGORICAL = {
    "discharged_to": "Where the patient went",
    "admission": "Type of admission",
    "main_diagnosis": "Main diagnosis",
    "A1Cresult": "HbA1c test result",
    "insulin": "Insulin dose",
    "change": "Diabetes medicine changed",
    "diabetesMed": "On diabetes medicine",
}
LABELS = NUMERIC | CATEGORICAL


def load() -> pd.DataFrame:
    if not CACHE.exists():
        CACHE.parent.mkdir(exist_ok=True)
        partial = CACHE.with_suffix(".part")
        urllib.request.urlretrieve(DATA_URL, partial)
        partial.replace(CACHE)
    with zipfile.ZipFile(CACHE) as z, z.open("diabetic_data.csv") as f:
        # "None" in the test columns means "not tested", so it must not be read as missing
        return pd.read_csv(f, na_values="?", keep_default_na=False, low_memory=False)


def diagnosis_group(code) -> str:
    """Group ICD-9 codes the way Strack et al. (2014) do."""
    if pd.isna(code) or str(code)[0] in "VE":
        return "Other"
    c = float(code)
    if 390 <= c < 460 or int(c) == 785:
        return "Heart and circulation"
    if 460 <= c < 520 or int(c) == 786:
        return "Breathing"
    if 520 <= c < 580 or int(c) == 787:
        return "Digestive"
    if int(c) == 250:
        return "Diabetes"
    if 800 <= c < 1000:
        return "Injury"
    if 710 <= c < 740:
        return "Muscle and bone"
    if 580 <= c < 630 or int(c) == 788:
        return "Kidney and urinary"
    if 140 <= c < 240:
        return "Cancer"
    return "Other"


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    # Patients who died or entered hospice cannot be helped by a readmission call
    df = raw[~raw["discharge_disposition_id"].isin(DIED_OR_HOSPICE)].copy()
    df["readmitted_30d"] = (df["readmitted"] == "<30").astype(int)
    df["age_mid"] = df["age"].str.extract(r"\[(\d+)")[0].astype(int) + 5
    df["discharged_to"] = df["discharge_disposition_id"].map(
        {1: "Home", 6: "Home with nursing care", 8: "Home with nursing care",
         3: "Nursing facility", 4: "Nursing facility", 24: "Nursing facility",
         22: "Rehabilitation", 2: "Another hospital", 5: "Another hospital"}
    ).fillna("Other or unknown")
    df["admission"] = df["admission_type_id"].map(
        {1: "Emergency", 2: "Urgent", 3: "Planned"}).fillna("Other or unknown")
    df["main_diagnosis"] = df["diag_1"].map(diagnosis_group)
    df["A1Cresult"] = df["A1Cresult"].replace(
        {"None": "Not tested", "Norm": "Normal", ">7": "Above 7%", ">8": "Above 8%"})
    return df.reset_index(drop=True)


def candidates() -> dict:
    num, cat = list(NUMERIC), list(CATEGORICAL)
    return {
        "Logistic regression": make_pipeline(
            make_column_transformer((StandardScaler(), num),
                                    (OneHotEncoder(handle_unknown="ignore"), cat)),
            LogisticRegression(max_iter=1000)),
        "Gradient boosting": make_pipeline(
            make_column_transformer(
                ("passthrough", num),
                (OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat)),
            HistGradientBoostingClassifier(
                learning_rate=.05, max_iter=200, min_samples_leaf=100, random_state=42)),
    }


def factor_rates(df: pd.DataFrame) -> dict:
    """Observed 30-day readmission rate by group, for the factors people ask about first."""
    capped = df["number_inpatient"].clip(upper=5)
    views = {
        "Hospital stays in the past year": capped.map(lambda n: "5 or more" if n == 5 else str(n)),
        "Where the patient went": df["discharged_to"],
        "Main diagnosis": df["main_diagnosis"],
        "Length of stay": pd.cut(df["time_in_hospital"], [0, 2, 4, 7, 14],
                                 labels=["1 to 2 days", "3 to 4 days", "5 to 7 days",
                                         "8 to 14 days"]).astype(str),
        "HbA1c test result": df["A1Cresult"],
    }
    ordered = {"Hospital stays in the past year", "Length of stay"}
    out = {}
    for name, key in views.items():
        g = df.groupby(key)["readmitted_30d"].agg(["mean", "size"])
        g = g.sort_index() if name in ordered else g.sort_values("mean", ascending=False)
        out[name] = [{"label": str(i), "rate": round(r["mean"] * 100, 1), "n": int(r["size"])}
                     for i, r in g.iterrows()]
    return out


def capacity_table(prob: np.ndarray, y: np.ndarray, groups: dict) -> list[dict]:
    """For each share of patients called (1% to 50%), who is reached and who is missed."""
    order = np.argsort(-prob, kind="stable")
    rows = []
    for pct in range(1, 51):
        called = np.zeros(len(y), bool)
        called[order[:round(len(y) * pct / 100)]] = True
        rows.append({
            "called": int(called.sum()), "caught": int(y[called].sum()),
            "groups": {g: [[round(float(called[k == n].mean()) * 100, 1),
                            round(float(called[(k == n) & (y == 1)].mean()) * 100, 1)]
                           for n in names] for g, (k, names) in groups.items()}})
    return rows


def split_by_patient(df: pd.DataFrame):
    """Keep every stay of a patient on the same side, so nobody is in both training and test."""
    return next(GroupShuffleSplit(1, test_size=.25, random_state=42)
                .split(df, groups=df["patient_nbr"]))


def run(raw: pd.DataFrame) -> dict:
    df = prepare(raw)
    X, y, patient = df[list(LABELS)], df["readmitted_30d"], df["patient_nbr"]
    train, test = split_by_patient(df)
    models = candidates()
    cv = {n: cross_val_score(m, X.iloc[train], y.iloc[train], groups=patient.iloc[train],
                             cv=GroupKFold(5), scoring="roc_auc").mean()
          for n, m in models.items()}
    best = max(cv, key=cv.get)
    y_test, summary = y.iloc[test].to_numpy(), []
    for name, m in models.items():
        p = m.fit(X.iloc[train], y.iloc[train]).predict_proba(X.iloc[test])[:, 1]
        summary.append({"name": name, "cv": round(float(cv[name]), 3),
                        "test": round(float(roc_auc_score(y_test, p)), 3),
                        "brier": round(float(brier_score_loss(y_test, p)), 4)})
        if name == best:
            prob = p

    imp = permutation_importance(models[best], X.iloc[test], y_test, scoring="roc_auc",
                                 n_repeats=3, random_state=42)
    drivers = sorted(zip(LABELS.values(), imp.importances_mean), key=lambda d: -d[1])[:8]

    people = df.iloc[test]
    views = {
        "Age": (pd.cut(people["age_mid"], [0, 50, 60, 70, 80, 120],
                       labels=["Under 50", "50 to 59", "60 to 69", "70 to 79", "80 and over"]),
                ["Under 50", "50 to 59", "60 to 69", "70 to 79", "80 and over"]),
        "Gender": (people["gender"], ["Female", "Male"]),
        "Race": (people["race"].fillna("Not recorded"),
                 ["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other", "Not recorded"]),
    }
    groups = {g: (np.asarray(k.astype(str)), names) for g, (k, names) in views.items()}

    decile = pd.qcut(pd.Series(prob).rank(method="first"), 10, labels=False)
    calibration = [{"expected": round(float(prob[decile == d].mean()) * 100, 1),
                    "actual": round(float(y_test[decile == d].mean()) * 100, 1),
                    "n": int((decile == d).sum())} for d in range(10)]
    return {
        "stays": len(df), "patients": int(patient.nunique()),
        "rate": round(float(y.mean()) * 100, 1),
        "test_n": len(test), "test_readmitted": int(y_test.sum()),
        "best": best, "models": summary,
        "drivers": [{"label": n, "value": round(float(v), 4)} for n, v in drivers],
        "factors": factor_rates(df),
        "calibration": calibration,
        "capacity": capacity_table(prob, y_test, groups),
        "groups": {g: [{"label": {"AfricanAmerican": "African American"}.get(n, n),
                        "n": int((k == n).sum()), "readmitted": int(y_test[k == n].sum())}
                       for n in names] for g, (k, names) in groups.items()},
    }


def main() -> None:
    results = run(load())
    template = Path("dashboard.html").read_text(encoding="utf-8")
    Path("site").mkdir(exist_ok=True)
    Path("site/index.html").write_text(
        template.replace("__DATA__", json.dumps(results, separators=(",", ":"))), encoding="utf-8")
    print(results["best"], results["models"])


if __name__ == "__main__":
    main()
