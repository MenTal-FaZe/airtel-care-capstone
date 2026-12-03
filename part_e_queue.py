"""E5: urgency-only vs risk-aware priority queues of 25 tickets. Usage: python part_e_queue.py"""
import json

import pandas as pd

N = 25
URGENCY = {"urgent": 0, "normal": 1, "low": 2}
BAND = {"High": 0, "Medium": 1, "Low": 2}


def queue(df, keys):
    return df.sort_values(keys).head(N)


def churn_rate(q, churned):
    subs = q["subscriber_id"].unique()
    return len(subs), float(churned.loc[subs].mean())


def main():
    ext = pd.read_csv("outputs/extraction_results.csv")
    ext = ext[ext["status"] == "accepted"]
    tickets = pd.read_csv("data/clean/tickets.csv")[["ticket_id", "subscriber_id", "created_at"]]
    scores = pd.read_csv("outputs/churn_scores.csv")
    churned = pd.read_csv("outputs/subscriber_features.csv").set_index("subscriber_id")["churned"]

    df = ext.merge(tickets, on="ticket_id").merge(scores, on="subscriber_id")
    df["u"], df["b"] = df["urgency"].map(URGENCY), df["risk_band"].map(BAND)
    urgency_only = queue(df, ["u", "created_at", "ticket_id"])
    risk_aware = queue(df, ["u", "b", "created_at", "ticket_id"])

    risk_aware[["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]].to_csv(
        "outputs/priority_queue.csv", index=False)
    base = float(churned.mean())
    n_u, rate_u = churn_rate(urgency_only, churned)
    n_r, rate_r = churn_rate(risk_aware, churned)
    out = {"base_churn_rate": round(base, 4), "urgency_only_distinct_subscribers": n_u,
           "urgency_only_churn_rate": round(rate_u, 4), "risk_aware_distinct_subscribers": n_r,
           "risk_aware_churn_rate": round(rate_r, 4), "risk_aware_lift": round(rate_r / base, 2),
           "urgency_only_low_band_tickets": int((urgency_only["risk_band"] == "Low").sum())}
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(out)


if __name__ == "__main__":
    main()
