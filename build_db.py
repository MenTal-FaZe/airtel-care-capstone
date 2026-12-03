"""Part B: build data/care.db from the clean files and prove the constraints work. Usage: python build_db.py"""
import os
import sqlite3

import pandas as pd

DB = "data/care.db"
SUB_COLS = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months", "monthly_charges_inr",
            "support_calls_30d", "autopay", "signup_date", "cancellation_reason", "retention_offer_declined", "churned"]


def connect():
    con = sqlite3.connect(DB)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def load(con):
    con.executescript(open("schema.sql", encoding="utf-8").read())
    subs = pd.read_csv("data/clean/subscribers.csv", dtype={"phone": str})[SUB_COLS]
    subs["autopay"] = (subs["autopay"] == "Yes").astype(int)
    tables = {
        "plans": pd.read_csv("data/plans.csv"),
        "subscribers": subs,
        "agents": pd.read_csv("data/agents.csv"),
        "tickets": pd.read_csv("data/clean/tickets.csv"),
        "monthly_usage": pd.read_csv("data/clean/monthly_usage.csv"),
    }
    for name, df in tables.items():
        df.to_sql(name, con, if_exists="append", index=False)
    con.commit()
    return pd.DataFrame([(t, con.execute("SELECT COUNT(*) FROM " + t).fetchone()[0]) for t in tables],
                        columns=["table", "rows"])


def constraint_tests(con):
    s = con.execute("SELECT * FROM subscribers WHERE subscriber_id = 'S0001'").fetchone()
    cols = ", ".join(SUB_COLS)
    marks = ", ".join("?" * len(SUB_COLS))
    row = lambda **kw: [kw.get(c, v) for c, v in zip(SUB_COLS, s)]
    insert_sub = "INSERT INTO subscribers (%s) VALUES (%s)" % (cols, marks)
    tests = [
        ("fk_unknown_plan", insert_sub, row(subscriber_id="S9001", phone="1111111111", plan_id="P99")),
        ("pk_duplicate", insert_sub, row(phone="1111111112")),
        ("unique_phone", insert_sub, row(subscriber_id="S9002")),
        ("not_null_name", insert_sub, row(subscriber_id="S9003", phone="1111111113", name=None)),
        ("fk_unknown_subscriber",
         "INSERT INTO tickets VALUES ('T9999', 'S9999', '2026-10-01T10:00:00', 'billing', 'app', 'Low', 'Delhi', 'A01', 1.0, 'x')",
         []),
    ]
    out = []
    for name, sql, params in tests:
        try:
            con.execute(sql, params)
            out.append((name, False, "no error"))
        except sqlite3.IntegrityError as e:
            out.append((name, True, str(e)))
        con.rollback()
    keep = [c for c in SUB_COLS if c != "support_calls_30d"]
    con.execute("INSERT INTO subscribers (%s) VALUES (%s)" % (", ".join(keep), ", ".join("?" * len(keep))),
                [v for c, v in zip(SUB_COLS, row(subscriber_id="S9004", phone="1111111114")) if c != "support_calls_30d"])
    country, calls = con.execute("SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9004'").fetchone()
    con.rollback()
    out.append(("defaults", False, "country=%s;support_calls_30d=%s" % (country, calls)))
    return pd.DataFrame(out, columns=["test", "raised", "message"])


def main():
    os.makedirs("outputs", exist_ok=True)
    if os.path.exists(DB):
        os.remove(DB)
    con = connect()
    counts = load(con)
    counts.to_csv("outputs/db_counts.csv", index=False)
    tests = constraint_tests(con)
    tests.to_csv("outputs/constraint_tests.csv", index=False)
    assert counts.equals(load_counts(con)), "constraint tests changed the row counts"
    con.close()
    print(counts.to_string(index=False))
    print(tests.to_string(index=False))


def load_counts(con):
    return pd.DataFrame([(t, con.execute("SELECT COUNT(*) FROM " + t).fetchone()[0])
                         for t in ["plans", "subscribers", "agents", "tickets", "monthly_usage"]], columns=["table", "rows"])


if __name__ == "__main__":
    main()
