# Tolerance note: SQLite ROUND rounds a half away from zero while pandas rounds a half to the even digit,
# so the two engines can differ by exactly 0.01 on a value ending in 5 (S1861 in q08: -15.63 vs -15.62).
# Numbers are therefore compared with abs(a - b) <= 0.01 + 1e-9, the 1e-9 absorbing floating-point error.
"""Part B: recompute SQL answers in pandas and DuckDB, compare, time the engines. Usage: python part_b_reconcile.py"""
import re
import shutil
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd

TOL = 0.01 + 1e-9


def named_queries():
    text = open("queries.sql", encoding="utf-8").read()
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    return {n: s.strip().rstrip(";") for n, s in zip(parts[1::2], parts[2::2])}


def same(a, b):
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return False
    for c in a.columns:
        x, y = a[c].reset_index(drop=True), b[c].reset_index(drop=True)
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            if not np.isclose(x.astype(float), y.astype(float), atol=TOL, rtol=0, equal_nan=True).all():
                return False
        elif not (x.astype(str) == y.astype(str)).all():
            return False
    return True


# ---------- pandas versions ----------
def pd_q02(subs, plans):
    m = plans.merge(subs, on="plan_id")
    g = m.groupby("plan_id").agg(subscribers=("subscriber_id", "count"), avg_charges_inr=("monthly_charges_inr", "mean"),
                                 churned=("churned", "sum")).reset_index()
    g["avg_charges_inr"] = g["avg_charges_inr"].round(2)
    g["churn_rate_pct"] = (100 * g.pop("churned") / g["subscribers"]).round(2)
    return g


def pd_q03(subs, plans):
    counts = subs.groupby("plan_id").size().rename("subscribers")
    out = plans[["plan_id", "plan_name"]].merge(counts, left_on="plan_id", right_index=True, how="left")
    out["subscribers"] = out["subscribers"].fillna(0).astype(int)
    return out.sort_values("plan_id").reset_index(drop=True)


def pd_q05(tickets):
    b = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"])
    r = set(tickets.loc[tickets["category"] == "router", "subscriber_id"])
    return pd.DataFrame([{"n_union_all": len(b) + len(r), "n_union": len(b | r), "n_intersect": len(b & r),
                          "n_billing_only": len(b - r)}])


def pd_q07(subs):
    d = subs[["city", "subscriber_id", "monthly_charges_inr"]].sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True])
    d["row_num"] = d.groupby("city").cumcount() + 1
    grp = d.groupby("city")["monthly_charges_inr"]
    d["rnk"] = grp.rank(method="min", ascending=False).astype(int)
    d["dense_rnk"] = grp.rank(method="dense", ascending=False).astype(int)
    d["city_avg_charges_inr"] = grp.transform("mean").round(2)
    return d[d["row_num"] <= 3].reset_index(drop=True)


def pd_q08(usage):
    u = usage.sort_values(["subscriber_id", "month"])
    g = u.groupby("subscriber_id")["data_gb"]
    u = u.assign(usage_sep_gb=g.shift(1), usage_3m_avg_gb=g.transform(lambda s: s.rolling(3, min_periods=1).mean()))
    u = u[u["month"] == "2026-10"].rename(columns={"data_gb": "usage_oct_gb"})
    u["usage_change_pct"] = (100 * (u["usage_oct_gb"] - u["usage_sep_gb"]) / u["usage_sep_gb"]).round(2)
    u["usage_3m_avg_gb"] = u["usage_3m_avg_gb"].round(2)
    return u[["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]].reset_index(drop=True)


def timed(fn):
    t = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t


def main():
    # Part D trains on this file; copying it here keeps the copy in committed code.
    shutil.copyfile("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")

    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON")
    q = named_queries()
    sql = {n: pd.read_sql_query(q[n], con) for n in ["q02_plan_summary", "q03_plan_leftjoin", "q05_set_operations",
                                                       "q07_top_per_city", "q08_usage_trend"]}
    subs = pd.read_sql_query("SELECT * FROM subscribers", con)
    plans = pd.read_sql_query("SELECT * FROM plans", con)
    tickets = pd.read_sql_query("SELECT * FROM tickets", con)
    usage = pd.read_sql_query("SELECT * FROM monthly_usage", con)

    duckdb.register("subscribers", subs)
    duckdb.register("monthly_usage", usage)
    other = {
        ("q02_plan_summary", "pandas"): pd_q02(subs, plans),
        ("q03_plan_leftjoin", "pandas"): pd_q03(subs, plans),
        ("q05_set_operations", "pandas"): pd_q05(tickets),
        ("q07_top_per_city", "pandas"): pd_q07(subs),
        ("q08_usage_trend", "pandas"): pd_q08(usage),
        ("q07_top_per_city", "duckdb"): duckdb.sql(q["q07_top_per_city"]).df(),
    }
    rows = [(n.split("_")[0], e, len(sql[n]), len(df), same(sql[n], df)) for (n, e), df in other.items()]
    pd.DataFrame(rows, columns=["query", "engine", "rows_sql", "rows_other", "match"]).to_csv(
        "outputs/sql_pandas_reconciliation.csv", index=False)

    unpaged = re.sub(r"\s+LIMIT\s+\d+\s+OFFSET\s+\d+\s*$", "", q["q01_filter"])
    with open("outputs/q01_unpaged_rows.txt", "w", encoding="utf-8") as f:
        f.write("%d\n" % len(pd.read_sql_query(unpaged, con)))

    timings = []
    for n, pdf in [("q07_top_per_city", lambda: pd_q07(subs)), ("q08_usage_trend", lambda: pd_q08(usage))]:
        timings += [("sqlite", n.split("_")[0], timed(lambda: pd.read_sql_query(q[n], con))[1]),
                    ("pandas", n.split("_")[0], timed(pdf)[1]),
                    ("duckdb", n.split("_")[0], timed(lambda: duckdb.sql(q[n]).df())[1])]
    pd.DataFrame(timings, columns=["engine", "query", "seconds"]).to_csv("outputs/engine_comparison.csv", index=False)
    con.close()
    print(pd.DataFrame(rows, columns=["query", "engine", "rows_sql", "rows_other", "match"]).to_string(index=False))


if __name__ == "__main__":
    main()
