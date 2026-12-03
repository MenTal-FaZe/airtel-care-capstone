"""Part C chart contract: each function returns a Figure whose title states the finding with its number. Never saved."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def chart_city_bar(tickets):
    closed = tickets[tickets["city"].isin(METROS) & tickets["resolution_hours"].notna()]
    means = closed.groupby("city")["resolution_hours"].mean().reindex(METROS)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(means.index, means.values, color="#826dba")
    ax.set_ylim(0, means.max() * 1.15)
    ax.set_ylabel("Mean resolution hours (closed tickets)")
    ax.set_title("Hyderabad tickets take longest: %.1f h vs %.1f h in Bengaluru"
                 % (means["Hyderabad"], means["Bengaluru"]))
    return fig


def chart_resolution_hist(tickets):
    x = tickets["resolution_hours"].dropna()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(x, bins=40, color="#44ad4d")
    ax.set_xlabel("Resolution hours")
    ax.set_ylabel("Closed tickets")
    ax.set_title("Right-skewed: median %.1f h, mean %.1f h, skew %.2f" % (x.median(), x.mean(), x.skew()))
    return fig


def chart_corr_heatmap(features):
    # retention_offer_declined is a Part D leak (recorded during cancellation), so it is not a candidate feature
    corr = features.drop(columns=["retention_offer_declined"], errors="ignore").select_dtypes("number").corr()
    top = corr["churned"].drop("churned").abs().idxmax()
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90)
    ax.set_yticks(range(len(corr)), corr.columns)
    fig.colorbar(im, ax=ax)
    ax.set_title("Strongest link to churn: %s (r = %.2f)" % (top, corr.loc[top, "churned"]))
    return fig
