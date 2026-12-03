"""Part A: audit, validate and clean subscribers; clean tickets and usage. Usage: python part_a_clean.py"""
import hashlib
import json
import os
import random

import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import dedupe, fetch_all
from schema_check import MISSING, SCHEMA, validate_record

RAW = "data/raw_subscribers.csv"
OUT_COLS = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months", "monthly_charges_inr",
            "support_calls_30d", "autopay", "signup_date", "cancellation_reason", "retention_offer_declined", "churned",
            "tenure_months_imputed", "monthly_charges_inr_imputed", "support_calls_30d_imputed", "billing_mismatch",
            "signup_date_invalid"]
IMPUTED = ["tenure_months", "monthly_charges_inr", "support_calls_30d"]


def read_raw():
    return pd.read_csv(RAW, dtype=str, keep_default_na=False)


def plan_ids():
    return set(pd.read_csv("data/plans.csv", dtype=str)["plan_id"])


def is_missing(s):
    return s.str.strip().isin(MISSING)


# ---------- audit ----------
def audit(raw):
    plans = plan_ids()
    num = lambda c: pd.to_numeric(raw[c], errors="coerce")
    tenure, charges, total = num("tenure_months"), num("monthly_charges_inr"), num("total_billed_inr")
    in_range = tenure.between(1, 72) & (charges > 0)
    pid = raw["plan_id"].str.strip()
    checks = [
        ("rows", len(raw)),
        ("exact_duplicate_rows", raw.duplicated().sum()),
        ("key_duplicate_rows_after_exact", raw.drop_duplicates()["subscriber_id"].duplicated().sum()),
        ("missing_tenure_months", is_missing(raw["tenure_months"]).sum()),
        ("missing_monthly_charges_inr", is_missing(raw["monthly_charges_inr"]).sum()),
        ("missing_support_calls_30d", is_missing(raw["support_calls_30d"]).sum()),
        ("missing_plan_id", is_missing(raw["plan_id"]).sum()),
        ("contract_distinct_raw", raw["contract"].nunique()),
        ("city_distinct_raw", raw["city"].nunique()),
        ("tenure_out_of_range", (tenure.notna() & ~tenure.between(1, 72)).sum()),
        ("monthly_charges_not_positive", (charges <= 0).sum()),
        ("billing_total_mismatch", (in_range & (total != tenure * charges)).sum()),
        ("unparseable_signup_date", pd.to_datetime(raw["signup_date"], errors="coerce").isna().sum()),
        ("unknown_plan_id", (~is_missing(pid) & ~pid.isin(plans)).sum()),
    ]
    return pd.DataFrame(checks, columns=["check", "value"])


# ---------- validation ----------
def violations(df, stage):
    counts, bad_rows = {}, 0
    for rec in df.to_dict("records"):
        probs = validate_record(rec, SCHEMA)
        bad_rows += bool(probs)
        for p in probs:
            counts[p] = counts.get(p, 0) + 1
    rows = [(stage, f, r, n) for (f, r), n in sorted(counts.items())]
    return rows + [(stage, "ALL", "rows_with_any_violation", bad_rows)]


# ---------- cleaning steps (each works on a copy) ----------
def trim(df):
    return df.apply(lambda s: s.str.strip().str.replace(r"\s+", " ", regex=True))


def to_missing(df):
    df = df.copy()
    for c in df.columns.drop("cancellation_reason"):
        df.loc[df[c].isin(MISSING), c] = pd.NA
    return df


def normalise(df):
    df = df.copy()
    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].str.replace(r"\D", "", regex=True).str[-10:]
    df["contract"] = (df["contract"].str.lower().str.replace(" ", "-")
                      .replace("mnth-to-month", "month-to-month"))
    df["city"] = df["city"].str.title()
    return df


def dedupe_rows(df):
    exact = df.drop_duplicates()
    # stable sort keeps file order inside equal keys, so keep="last" picks the later row on a last_updated tie
    latest = (exact.sort_values(["subscriber_id", "last_updated"], kind="stable")
              .drop_duplicates("subscriber_id", keep="last").sort_index())
    return latest, len(df) - len(exact), len(exact) - len(latest)


def reject_plans(df):
    plans = plan_ids()
    missing = df["plan_id"].isna()
    unknown = ~missing & ~df["plan_id"].isin(plans)
    rejected = pd.DataFrame({"entity": "subscriber", "record_id": df.loc[missing | unknown, "subscriber_id"],
                             "reason": ["missing_plan_id" if m else "unknown_plan_id" for m in missing[missing | unknown]]})
    return df[~(missing | unknown)].copy(), rejected


def to_numbers(df):
    df = df.copy()
    for c in ["tenure_months", "monthly_charges_inr", "support_calls_30d", "total_billed_inr"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.loc[~df["tenure_months"].between(1, 72), "tenure_months"] = pd.NA
    df.loc[df["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = pd.NA
    return df


def impute(df):
    df = df.copy()
    for c in IMPUTED:
        df[c + "_imputed"] = df[c].isna()
    df["tenure_months"] = df["tenure_months"].fillna(df["tenure_months"].median())
    df["support_calls_30d"] = df["support_calls_30d"].fillna(df["support_calls_30d"].median())
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(
        df.groupby("plan_id")["monthly_charges_inr"].transform("median"))
    return df


def fix_dates(df):
    df = df.copy()
    d = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = d.isna()
    df["signup_date"] = d.dt.strftime("%Y-%m-%d").fillna("")
    return df


def flag_billing(df):
    df = df.copy()
    clean = ~df["tenure_months_imputed"] & ~df["monthly_charges_inr_imputed"]
    df["billing_mismatch"] = clean & (df["total_billed_inr"] != df["tenure_months"] * df["monthly_charges_inr"])
    return df


def clean_subscribers(raw):
    df = normalise(to_missing(trim(raw)))
    df, n_exact, n_stale = dedupe_rows(df)
    df, rejected = reject_plans(df)
    df = flag_billing(fix_dates(impute(to_numbers(df))))
    for c in ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]:
        df[c] = df[c].astype(int)
    df = df.sort_values("subscriber_id").reset_index(drop=True)[OUT_COLS]
    return df, rejected, n_exact, n_stale


def write_and_hash(df, path="data/clean/subscribers.csv"):
    df.to_csv(path, index=False)
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# ---------- imputation cost experiment ----------
def imputation_experiment(clean):
    known = clean[~clean["monthly_charges_inr_imputed"]].reset_index(drop=True)
    hide = random.Random(7).sample(range(len(known)), 200)
    test, rest = known.loc[hide], known.drop(index=hide)
    plan_med = rest.groupby("plan_id")["monthly_charges_inr"].median()
    preds = {"global_mean": rest["monthly_charges_inr"].mean(),
             "global_median": rest["monthly_charges_inr"].median(),
             "plan_median": test["plan_id"].map(plan_med)}
    return pd.DataFrame([(k, (test["monthly_charges_inr"] - p).abs().mean()) for k, p in preds.items()],
                        columns=["strategy", "mae_inr"])


def main():
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("data/clean", exist_ok=True)
    raw = read_raw()
    audit(raw).to_csv("outputs/audit_report.csv", index=False)

    subs, rejected_subs, n_exact, n_stale = clean_subscribers(raw)
    sha1 = write_and_hash(subs)
    subs, rejected_subs, n_exact, n_stale = clean_subscribers(read_raw())   # second full run must be byte-identical
    sha2 = write_and_hash(subs)

    clean_str = pd.read_csv("data/clean/subscribers.csv", dtype=str, keep_default_na=False)
    pd.DataFrame(violations(raw, "raw") + violations(clean_str, "clean"),
                 columns=["stage", "field", "rule", "violations"]).to_csv("outputs/validation_report.csv", index=False)

    rows, _ = fetch_all(MockTicketAPI(), sleep=lambda s: None)
    tickets = pd.DataFrame(dedupe(rows))
    known = set(subs["subscriber_id"])
    orphan_t = ~tickets["subscriber_id"].isin(known)
    tickets = tickets[~orphan_t].copy()
    tickets["created_at"] = pd.to_datetime(tickets["created_at"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    tickets = tickets.sort_values("ticket_id")
    tickets.to_csv("data/clean/tickets.csv", index=False)

    usage = pd.read_csv("data/monthly_usage.csv", dtype={"subscriber_id": str, "month": str})
    orphan_u = ~usage["subscriber_id"].isin(known)
    usage[~orphan_u].to_csv("data/clean/monthly_usage.csv", index=False)

    rejected = pd.concat([
        rejected_subs,
        pd.DataFrame({"entity": "ticket", "record_id": pd.DataFrame(dedupe(rows)).loc[orphan_t.values, "ticket_id"].values,
                      "reason": "orphan_subscriber"}),
        pd.DataFrame({"entity": "monthly_usage",
                      "record_id": usage.loc[orphan_u, "subscriber_id"] + "|" + usage.loc[orphan_u, "month"],
                      "reason": "orphan_subscriber"})])
    rejected.to_csv("outputs/rejected_rows.csv", index=False)

    log = {"exact_duplicates_dropped": n_exact, "stale_key_duplicates_dropped": n_stale,
           "rejected_subscribers": len(rejected_subs),
           "imputed_tenure_months": int(subs["tenure_months_imputed"].sum()),
           "imputed_monthly_charges_inr": int(subs["monthly_charges_inr_imputed"].sum()),
           "imputed_support_calls_30d": int(subs["support_calls_30d_imputed"].sum()),
           "billing_mismatch_flagged": int(subs["billing_mismatch"].sum()),
           "signup_date_invalid_flagged": int(subs["signup_date_invalid"].sum()),
           "subscribers_out": len(subs), "tickets_out": len(tickets), "usage_rows_out": int((~orphan_u).sum()),
           "rejected_tickets": int(orphan_t.sum()), "rejected_usage_rows": int(orphan_u.sum()),
           "sha256_run1": sha1, "sha256_run2": sha2}
    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)

    imputation_experiment(subs).to_csv("outputs/imputation_experiment.csv", index=False)
    print(log)


if __name__ == "__main__":
    main()
