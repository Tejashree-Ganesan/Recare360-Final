"""Train, compare and persist the 30-day readmission model.

Run:  python -m app.ml.train
"""
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from app.core.config import settings
from app.ml import features as F

SEED = 42
# Expired / hospice dispositions cannot be readmitted -> excluded from the cohort.
EXCLUDE_DISPOSITION = {11, 13, 14, 19, 20, 21}


def load_cohort():
    path = Path(settings.DATA_DIR) / "diabetic_data.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Download the UCI 'Diabetes 130-US hospitals' dataset (see README).")
    df = pd.read_csv(path, na_values=[], keep_default_na=False).replace("", np.nan)
    df = df[~df["discharge_disposition_id"].astype(int).isin(EXCLUDE_DISPOSITION)].sort_values("encounter_id")
    y = (df["readmitted"] == "<30").astype(int)          # <30 = positive; >30 / NO = negative
    return F.build_from_uci(df), y, df["patient_nbr"], df["encounter_id"]


def metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    bins = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(p, bins) - 1, 0, 9)
    calib = [{"bin": f"{bins[i]:.1f}-{bins[i+1]:.1f}", "n": int((idx == i).sum()),
              "mean_predicted": float(p[idx == i].mean()), "observed_rate": float(y[idx == i].mean())}
             for i in range(10) if (idx == i).sum() > 0]
    return {
        "roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
        "precision": float(precision_score(y, pred, zero_division=0)), "recall": float(recall_score(y, pred)),
        "f1": float(f1_score(y, pred)), "brier": float(brier_score_loss(y, p)), "threshold": float(thr),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "calibration": calib,
    }


def best_f1_threshold(y, p):
    ts = np.unique(np.quantile(p, np.linspace(0.5, 0.99, 100)))
    return float(ts[int(np.argmax([f1_score(y, (p >= t).astype(int)) for t in ts]))])


def main():
    t0 = time.time()
    raw, y, groups, enc_ids = load_cohort()
    print(f"cohort rows={len(raw)} patients={groups.nunique()} positive_rate={y.mean():.4f}")

    # Patient-grouped split: train / validation / test. No patient appears in two partitions.
    tr_idx, te_idx = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(raw, y, groups))
    a, b = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(raw.iloc[tr_idx], y.iloc[tr_idx], groups.iloc[tr_idx]))
    tr, va, te = tr_idx[a], tr_idx[b], te_idx
    assert not (set(groups.iloc[tr_idx]) & set(groups.iloc[te])) and not (set(groups.iloc[tr]) & set(groups.iloc[va]))

    categories = {c: sorted(raw[c].astype(str).unique().tolist()) for c in F.CATEGORICAL}
    medians = {c: float(raw.iloc[tr][c].median()) for c in F.NUMERIC}
    X = F.encode(raw, categories, None, medians)
    columns = list(X.columns)
    Xtr, Xva, Xte, ytr, yva, yte = X.iloc[tr], X.iloc[va], X.iloc[te], y.iloc[tr], y.iloc[va], y.iloc[te]

    pos_w = float((ytr == 0).sum() / (ytr == 1).sum())       # class-imbalance handling
    scaler = StandardScaler().fit(Xtr)
    candidates = {
        "logistic_regression": LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5),
        "random_forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=20, max_depth=14,
                                                class_weight="balanced_subsample", n_jobs=-1, random_state=SEED),
        "xgboost": XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8,
                                 colsample_bytree=0.8, scale_pos_weight=pos_w, eval_metric="aucpr",
                                 n_jobs=-1, random_state=SEED, early_stopping_rounds=30),
    }

    def score(name, m, Xd):
        return m.predict_proba(scaler.transform(Xd) if name == "logistic_regression" else Xd)[:, 1]

    results, fitted = {}, {}
    for name, m in candidates.items():
        t = time.time()
        if name == "logistic_regression":
            m.fit(scaler.transform(Xtr), ytr)
        elif name == "xgboost":
            m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        else:
            m.fit(Xtr, ytr)
        pva = score(name, m, Xva)
        results[name] = {"validation_pr_auc": float(average_precision_score(yva, pva)),
                         "validation_roc_auc": float(roc_auc_score(yva, pva)), "fit_seconds": round(time.time() - t, 1)}
        fitted[name] = (m, pva)
        print(name, results[name])

    # Selection is by validation PR-AUC (the metric that matters under class imbalance).
    chosen = max(results, key=lambda k: results[k]["validation_pr_auc"])
    model, pva = fitted[chosen]
    # Isotonic calibration on the validation set turns class-weighted scores into usable probabilities.
    calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(pva, yva)
    thr = best_f1_threshold(yva, calibrator.predict(pva))
    test = metrics(yte.values, calibrator.predict(score(chosen, model, Xte)), thr)

    comparison = {}
    for name, (m, pv) in fitted.items():
        comparison[name] = {**results[name], "test_uncalibrated": metrics(yte.values, score(name, m, Xte), best_f1_threshold(yva, pv))}

    version = f"{chosen}-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M')}"
    bundle = {
        "version": version, "algorithm": chosen, "model": model, "calibrator": calibrator,
        "scaler": scaler if chosen == "logistic_regression" else None,
        "columns": columns, "categories": categories, "medians": medians,
        "background": Xtr.sample(500, random_state=SEED), "default_threshold": thr, "base_rate": float(y.mean()),
        "test_encounter_ids": enc_ids.iloc[te].astype(int).tolist(),
        "critical_threshold": float(np.quantile(calibrator.predict(pva), 0.95)),
    }
    out = Path(settings.ARTIFACT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out / "model.joblib")
    report = {
        "model_version": version, "algorithm": chosen, "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "UCI Diabetes 130-US Hospitals (1999-2008)", "cohort_rows": int(len(raw)),
        "unique_patients": int(groups.nunique()), "positive_rate": float(y.mean()),
        "split": {"method": "GroupShuffleSplit by patient_nbr", "train_rows": int(len(tr)),
                  "validation_rows": int(len(va)), "test_rows": int(len(te))},
        "selection_metric": "validation PR-AUC", "candidates": comparison, "selected_test_metrics": test,
        "features": F.RAW_FEATURES,
        "excluded_for_leakage": ["readmitted (target)", "patients discharged as expired/hospice", "any post-discharge information"],
        "limitations": [
            "Trained on 1999-2008 US diabetes-encounter data; may not generalise to other populations or eras.",
            "Probabilities are isotonic-calibrated on a validation split; risk thresholds are configurable and NOT clinically validated.",
            "Feature contributions are statistical associations in the model, not clinical causation.",
        ],
    }
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    lines = ["# ReCare 360 model evaluation\n", f"Selected: **{chosen}** (`{version}`) by validation PR-AUC.\n",
             "| Model | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Test Recall | Test Precision | Test F1 |", "|---|---|---|---|---|---|---|"]
    for n, r in comparison.items():
        t = r["test_uncalibrated"]
        lines.append(f"| {n} | {r['validation_pr_auc']:.3f} | {t['pr_auc']:.3f} | {t['roc_auc']:.3f} | {t['recall']:.3f} | {t['precision']:.3f} | {t['f1']:.3f} |")
    lines += ["", "## Selected model (calibrated) - held-out test set", "```json", json.dumps(test, indent=2), "```", "",
              "## Limitations", *[f"- {l}" for l in report["limitations"]]]
    (out / "MODEL_EVALUATION.md").write_text("\n".join(lines))
    print("chosen", chosen, version, {k: round(v, 3) for k, v in test.items() if isinstance(v, float)})
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
