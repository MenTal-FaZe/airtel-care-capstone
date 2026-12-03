"""Part C: descriptives, sampling, CLT, five hypothesis tests, intervals and error rates. Usage: python part_c_stats.py"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05
METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def load_closed():
    t = pd.read_csv("data/clean/tickets.csv")
    return t[t["resolution_hours"].notna()].reset_index(drop=True)


def descriptives(x):
    return pd.DataFrame([("n", len(x)), ("mean", x.mean()), ("median", x.median()), ("std_sample", x.std(ddof=1)),
                         ("std_population", x.std(ddof=0)), ("skew", x.skew()), ("q1", x.quantile(0.25)),
                         ("q3", x.quantile(0.75))], columns=["metric", "value"])


def outliers(x):
    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    rows = [("iqr", k, int((x > q3 + k * (q3 - q1)).sum())) for k in (1.0, 1.5, 3.0)]
    z = (x - x.mean()) / x.std(ddof=0)
    return pd.DataFrame(rows + [("zscore", 3, int((z.abs() > 3).sum()))], columns=["method", "parameter", "count"])


def sampling(df):
    pop_mean = df["resolution_hours"].mean()
    pop_share = df["city"].value_counts(normalize=True)
    samples = {"srs": df.sample(400, random_state=7),
               "stratified": df.groupby("city", group_keys=False).sample(frac=400 / len(df), random_state=7),
               "convenience": df.sort_values(["city", "ticket_id"]).head(400)}
    rows = []
    for name, s in samples.items():
        share = s["city"].value_counts(normalize=True).reindex(pop_share.index, fill_value=0)
        rows.append((name, len(s), abs(s["resolution_hours"].mean() - pop_mean), 0.5 * (share - pop_share).abs().sum()))
    return pd.DataFrame(rows, columns=["method", "n", "mean_error", "city_tvd"])


def clt(values):
    rng = np.random.default_rng(42)
    means = pd.Series([rng.choice(values, size=50, replace=True).mean() for _ in range(500)])
    se = values.std(ddof=0) / np.sqrt(50)
    return {"empirical_sd_of_means": means.std(ddof=1), "theoretical_se": se, "ratio": means.std(ddof=1) / se,
            "skew_of_means": means.skew(), "skew_of_population": pd.Series(values).skew()}


def t_one_sample(x, mu):
    t = (x.mean() - mu) / (x.std(ddof=1) / np.sqrt(len(x)))
    return t, len(x) - 1, 2 * stats.t.sf(abs(t), len(x) - 1)


def row(test_id, desc, stat, df, p):
    return (test_id, desc, stat, df, p, "reject_H0" if p < ALPHA else "fail_to_reject_H0")


def hypothesis_tests(df, agents):
    x = df["resolution_hours"]
    rows = [row("T1", "one-sample t: mean resolution hours = 24", *t_one_sample(x, 24))]

    weekday = pd.to_datetime(df["created_at"]).dt.day_of_week < 5
    a, b = x[weekday], x[~weekday]
    t2 = (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    df2 = len(a) + len(b) - 2   # deliberate simplification stated in the brief
    rows.append(row("T2", "two-sample t: weekday vs weekend mean hours", t2, df2, 2 * stats.t.sf(abs(t2), df2)))

    d = agents["hours_before"] - agents["hours_after"]
    rows.append(row("T3", "paired t: agent hours before - after training = 0", *t_one_sample(d, 0)))

    metro = df[df["city"].isin(METROS)]
    f, p4 = stats.f_oneway(*[metro.loc[metro["city"] == c, "resolution_hours"] for c in METROS])
    rows.append(row("T4", "one-way ANOVA: mean hours equal across 4 metros (df between groups)", f, len(METROS) - 1, p4))

    chi2, p5, dof, _ = stats.chi2_contingency(pd.crosstab(metro["city"], metro["channel"]))
    rows.append(row("T5", "chi-square independence: channel mix vs metro city", chi2, dof, p5))
    return pd.DataFrame(rows, columns=["test_id", "description", "statistic", "df", "p_value", "decision"])


def confidence_intervals(df):
    rows = []
    for c in METROS:
        x = df.loc[df["city"] == c, "resolution_hours"]
        half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
        rows.append((c, len(x), x.mean(), x.mean() - half, x.mean() + half))
    return pd.DataFrame(rows, columns=["city", "n", "mean", "ci_low", "ci_high"])


def error_rates(values):
    rows = []
    for true_mean, n in [(24, 40), (28, 40), (24, 160), (28, 160)]:
        pop = values - values.mean() + true_mean
        rng = np.random.default_rng(11)
        crit = stats.t.ppf(0.975, n - 1)
        rejects = 0
        for _ in range(2000):
            s = rng.choice(pop, size=n, replace=True)
            rejects += abs((s.mean() - 24) / (s.std(ddof=1) / np.sqrt(n))) > crit
        rows.append((true_mean, n, rejects / 2000))
    return pd.DataFrame(rows, columns=["true_mean", "sample_size", "rejection_rate"])


def main():
    os.makedirs("outputs", exist_ok=True)
    df = load_closed()
    x = df["resolution_hours"]
    values = x.to_numpy()
    descriptives(x).to_csv("outputs/descriptives.csv", index=False)
    outliers(x).to_csv("outputs/outliers.csv", index=False)
    sampling(df).to_csv("outputs/sampling.csv", index=False)
    with open("outputs/clt.json", "w", encoding="utf-8") as f:
        json.dump(clt(values), f, indent=2)
    hypothesis_tests(df, pd.read_csv("data/agents.csv")).to_csv("outputs/hypothesis_tests.csv", index=False)
    confidence_intervals(df).to_csv("outputs/confidence_intervals.csv", index=False)
    error_rates(values).to_csv("outputs/error_rates.csv", index=False)


if __name__ == "__main__":
    main()
