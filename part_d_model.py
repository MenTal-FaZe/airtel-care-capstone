"""Part D: churn model, leakage check, model families, imbalance, money-based threshold, scores.
Usage: python part_d_model.py"""
import json
import os
import time

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
NUMERIC = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay", "tickets_90d", "avg_resolution_hours",
           "high_priority_tickets", "usage_change_pct", "usage_3m_avg_gb"]
CANDIDATES = NUMERIC + ["line", "contract"]
LEAKS = ["retention_offer_declined", "cancellation_reason"]
CONTACT_COST, RETAIN_RATE, SUBSCRIBER_VALUE = 500, 0.35, 4800
THRESHOLDS = [round(t, 2) for t in np.arange(0.10, 0.701, 0.05)]
CV = StratifiedKFold(5, shuffle=True, random_state=SEED)


def pipe(model):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def lr(**kw):
    return LogisticRegression(max_iter=1000, random_state=SEED, **kw)


MODELS = {
    "lr": lr(),
    **{"knn_k%d" % k: KNeighborsClassifier(n_neighbors=k) for k in (3, 5, 7, 9, 11)},
    "knn_k7_manhattan": KNeighborsClassifier(n_neighbors=7, p=1),
    "dt_entropy": DecisionTreeClassifier(criterion="entropy", random_state=SEED),
    "dt_gini": DecisionTreeClassifier(criterion="gini", random_state=SEED),
    "dt_entropy_d4": DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED),
    **{"rf_%d" % n: RandomForestClassifier(n_estimators=n, random_state=SEED) for n in (10, 20, 50, 100)},
    **{"gb_lr%s" % r: GradientBoostingClassifier(learning_rate=r, max_depth=3, n_estimators=100, random_state=SEED)
       for r in (0.1, 0.5)},
}


def net_value(tp, fp, cost=CONTACT_COST):
    return round(tp * RETAIN_RATE * SUBSCRIBER_VALUE - (tp + fp) * cost, 2)   # round drops float noise, not rupees


def load():
    df = pd.read_csv("outputs/subscriber_features.csv")
    df[["tickets_90d", "high_priority_tickets"]] = df[["tickets_90d", "high_priority_tickets"]].fillna(0)
    df["cancellation_reason"] = df["cancellation_reason"].notna().astype(int)   # "is not empty" indicator
    X = pd.get_dummies(df[CANDIDATES], columns=["line", "contract"], drop_first=True).astype(float)
    return df, X, df["churned"]


def leakage_scan(df):
    rows = []
    for c in NUMERIC + LEAKS:
        x = df[c].fillna(df[c].median())
        a = roc_auc_score(df["churned"], x)
        rows.append((c, max(a, 1 - a), max(a, 1 - a) >= 0.90))
    return pd.DataFrame(rows, columns=["feature", "single_feature_auc", "flagged"])


def leakage_models(df, X, train_idx, test_idx, y_train, y_test):
    rows = []
    for variant, data in [("clean", X), ("with_leaks", X.join(df[LEAKS].astype(float)))]:
        m = pipe(lr()).fit(data.loc[train_idx], y_train)
        coefs = pd.Series(np.abs(m[-1].coef_[0]), index=data.columns)
        auc = roc_auc_score(y_test, m.predict_proba(data.loc[test_idx])[:, 1])
        rows.append((variant, auc, coefs.max(), coefs.drop(coefs.idxmax()).median()))
    return pd.DataFrame(rows, columns=["variant", "test_auc", "largest_abs_coefficient", "median_abs_other_coefficients"])


def compare_models(X_train, y_train):
    rows = []
    for name, model in MODELS.items():
        r = cross_validate(pipe(model), X_train, y_train, cv=CV, scoring=["f1", "roc_auc", "accuracy"],
                           return_train_score=True)
        auc, sd = r["test_roc_auc"].mean(), r["test_roc_auc"].std(ddof=1)
        rows.append((name, r["test_f1"].mean(), r["test_f1"].std(ddof=1), auc, sd, auc - 2 * sd, auc + 2 * sd,
                     r["test_accuracy"].mean(), r["train_accuracy"].mean(), r["fit_time"].mean()))
    return pd.DataFrame(rows, columns=["model", "cv_f1_mean", "cv_f1_std", "cv_auc_mean", "cv_auc_std", "cv_auc_low",
                                       "cv_auc_high", "cv_accuracy_mean", "train_accuracy_mean", "fit_seconds_mean"])


def scores(y, pred, prob):
    return (accuracy_score(y, pred), precision_score(y, pred), recall_score(y, pred), f1_score(y, pred),
            roc_auc_score(y, prob))


def imbalance(X_train, X_test, y_train, y_test):
    prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(X_train)
    tr, te = prep.transform(X_train), prep.transform(X_test)
    Xs, ys = SMOTE(random_state=SEED).fit_resample(tr, y_train)
    rows = []
    for name, model, (a, b) in [("none", lr(), (tr, y_train)), ("class_weight_balanced", lr(class_weight="balanced"),
                                                                 (tr, y_train)), ("smote", lr(), (Xs, ys))]:
        m = model.fit(a, b)
        rows.append((name, *scores(y_test, m.predict(te), m.predict_proba(te)[:, 1])))
    table = pd.DataFrame(rows, columns=["strategy", "accuracy", "precision", "recall", "f1", "roc_auc"])
    return table, len(ys), int(ys.sum())


def threshold_table(y_test, prob):
    rows = []
    for t in THRESHOLDS:
        call = prob >= t
        tp, fp, fn = int((call & (y_test == 1)).sum()), int((call & (y_test == 0)).sum()), int((~call & (y_test == 1)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn)
        rows.append((t, tp, fp, fn, p, r, 2 * p * r / (p + r) if p + r else 0.0, net_value(tp, fp)))
    return pd.DataFrame(rows, columns=["threshold", "tp", "fp", "fn", "precision", "recall", "f1", "net_value_inr"])


def main():
    os.makedirs("outputs", exist_ok=True)
    df, X, y = load()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)

    pd.DataFrame(leakage_scan(df)).to_csv("outputs/leakage_scan.csv", index=False)
    leakage_models(df, X, X_train.index, X_test.index, y_train, y_test).to_csv(
        "outputs/leakage_model_comparison.csv", index=False)

    compare_models(X_train, y_train).to_csv("outputs/model_comparison.csv", index=False)

    imb, smote_rows, smote_churners = imbalance(X_train, X_test, y_train, y_test)
    imb.to_csv("outputs/imbalance_comparison.csv", index=False)
    with open("outputs/split_and_baseline.json", "w", encoding="utf-8") as f:
        json.dump({"train_rows": len(X_train), "test_rows": len(X_test), "train_churners": int(y_train.sum()),
                   "test_churners": int(y_test.sum()), "lazy_accuracy": float((y_test == 0).mean()), "lazy_recall": 0.0,
                   "smote_train_rows": smote_rows, "smote_train_churners": smote_churners}, f, indent=2)

    model = pipe(lr()).fit(X_train, y_train)
    prob = model.predict_proba(X_test)[:, 1]
    table = threshold_table(y_test.to_numpy(), prob)
    table.to_csv("outputs/threshold_table.csv", index=False)
    best = table.loc[table["net_value_inr"].idxmax()]          # idxmax takes the first (lower) threshold on a tie
    f1_best = table.loc[table["f1"].idxmax()]
    doubled = net_value(table["tp"], table["fp"], cost=2 * CONTACT_COST)
    chosen = {"threshold": float(best["threshold"]), "net_value_inr": float(best["net_value_inr"]),
              "f1_optimal_threshold": float(f1_best["threshold"]), "net_value_at_f1_optimal_inr": float(f1_best["net_value_inr"]),
              "doubled_cost_best_threshold": float(table.loc[doubled.idxmax(), "threshold"]),
              "doubled_cost_best_net_value_inr": float(doubled.max())}
    with open("outputs/chosen_threshold.json", "w", encoding="utf-8") as f:
        json.dump(chosen, f, indent=2)

    pd.DataFrame({"feature": X.columns, "coefficient": model[-1].coef_[0]}).to_csv("outputs/lr_coefficients.csv", index=False)

    T = chosen["threshold"]
    oof = cross_val_predict(pipe(lr()), X, y, cv=CV, method="predict_proba")[:, 1].round(4)
    band = np.where(oof >= T, "High", np.where(oof >= T / 2, "Medium", "Low"))
    pd.DataFrame({"subscriber_id": df["subscriber_id"], "churn_probability": oof, "risk_band": band}).to_csv(
        "outputs/churn_scores.csv", index=False)
    bands = pd.DataFrame({"band": band, "churned": y})
    summary = {"oof_roc_auc": roc_auc_score(y, oof), "threshold": T,
               "rows_per_band": bands["band"].value_counts().reindex(["High", "Medium", "Low"]).astype(int).to_dict(),
               "churn_rate_per_band": bands.groupby("band")["churned"].mean().reindex(["High", "Medium", "Low"]).to_dict()}
    with open("outputs/churn_scores_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(chosen), json.dumps(summary))


if __name__ == "__main__":
    t0 = time.perf_counter()
    main()
    print("seconds", round(time.perf_counter() - t0, 1))
