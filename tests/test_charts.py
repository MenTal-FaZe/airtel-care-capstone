import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from charts import chart_city_bar, chart_corr_heatmap, chart_resolution_hist


def tickets():
    return pd.read_csv("data/clean/tickets.csv")


def has_digit(fig):
    return any(ch.isdigit() for ch in fig.axes[0].get_title())


def test_city_bar_title_has_a_digit():
    fig = chart_city_bar(tickets())
    assert has_digit(fig)
    plt.close(fig)


def test_city_bar_starts_at_zero_without_legend():
    fig = chart_city_bar(tickets())
    ax = fig.axes[0]
    assert ax.get_ylim()[0] == 0
    assert ax.get_legend() is None
    plt.close(fig)


def test_hist_title_has_a_digit():
    fig = chart_resolution_hist(tickets())
    assert has_digit(fig)
    plt.close(fig)


def test_hist_has_more_than_5_bars():
    fig = chart_resolution_hist(tickets())
    assert len(fig.axes[0].patches) > 5
    plt.close(fig)


def test_heatmap_title_has_a_digit():
    fig = chart_corr_heatmap(pd.read_csv("outputs/subscriber_features.csv"))
    assert has_digit(fig)
    plt.close(fig)
