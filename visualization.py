from __future__ import print_function

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import FuncFormatter

from data_analysis import analyse
from data_cleaning import CHARTS_DIR, ensure_output_dirs, run_cleaning

try:  
    from pandas.plotting import register_matplotlib_converters
    register_matplotlib_converters()
except ImportError:
    pass

BLUE, ORANGE, GREY = "#2563a8", "#d9731a", "#9aa5b1"


def money(value, _=None):
    if abs(value) >= 1e6:
        return u"\u00a3{0:.1f}M".format(value / 1e6)
    if abs(value) >= 1e3:
        return u"\u00a3{0:.0f}k".format(value / 1e3)
    return u"\u00a3{0:.0f}".format(value)


def save(fig, name):
    fig.tight_layout()
    path = os.path.join(CHARTS_DIR, name)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print("Saved outputs/charts/" + name)


def plot_monthly_trend(monthly):
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(monthly))
    colours = [BLUE] * (len(monthly) - 1) + [GREY]  # last month is partial
    ax.bar(x, monthly["Revenue"].values, color=colours)
    for i, value in enumerate(monthly["Revenue"].values):
        ax.text(i, value, money(value), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(list(monthly.index), rotation=45, ha="right")
    ax.yaxis.set_major_formatter(FuncFormatter(money))
    ax.set_title("Monthly sales trend (grey month has data to 9 December only)")
    ax.set_ylabel("Sales")
    save(fig, "monthly_sales_trend.png")


def plot_top_products(by_revenue, by_units):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    panels = [(axes[0], by_revenue.head(10), "Revenue", BLUE, "Top 10 products by revenue"),
              (axes[1], by_units.head(10), "Units", ORANGE, "Top 10 products by units sold")]
    for ax, table, column, colour, title in panels:
        table = table.iloc[::-1]
        y = np.arange(len(table))
        ax.barh(y, table[column].values, color=colour)
        ax.set_yticks(y)
        ax.set_yticklabels([d[:32] for d in table["Description"]], fontsize=8)
        ax.set_title(title)
    axes[0].xaxis.set_major_formatter(FuncFormatter(money))
    axes[1].xaxis.set_major_formatter(FuncFormatter(lambda v, _: "{0:,.0f}".format(v)))
    save(fig, "product_sales_comparison.png")


def plot_categories(category):
    table = category.iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 6))
    y = np.arange(len(table))
    ax.barh(y, table["Revenue"].values, color=BLUE)
    for i, (value, share) in enumerate(zip(table["Revenue"], table["SharePercent"])):
        ax.text(value, i, " {0:.1f}%".format(share), va="center", fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels(list(table.index))
    ax.set_xlim(0, table["Revenue"].max() * 1.12)
    ax.xaxis.set_major_formatter(FuncFormatter(money))
    ax.set_title("Category-wise sales (categories derived from descriptions)")
    save(fig, "category_sales_distribution.png")


def plot_revenue_distribution(sales):
    orders = sales.groupby("InvoiceNo")["TotalPrice"].sum()
    bins = np.logspace(np.log10(max(orders.min(), 0.1)), np.log10(orders.max()), 50)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(orders.values, bins=bins, color=BLUE)
    ax.set_xscale("log")
    ax.axvline(orders.median(), color=ORANGE, linestyle="--",
               label="Median " + money(orders.median()))
    ax.axvline(orders.mean(), color="black", linestyle=":",
               label="Mean " + money(orders.mean()))
    ax.xaxis.set_major_formatter(FuncFormatter(money))
    ax.set_title("Revenue distribution per order (logarithmic scale)")
    ax.set_xlabel("Order value")
    ax.set_ylabel("Number of orders")
    ax.legend()
    save(fig, "revenue_distribution.png")


def plot_country(country):
    table = country[country.index != "United Kingdom"].head(8).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 5))
    y = np.arange(len(table))
    ax.barh(y, table["Revenue"].values, color=BLUE)
    ax.set_yticks(y)
    ax.set_yticklabels(list(table.index))
    ax.xaxis.set_major_formatter(FuncFormatter(money))
    ax.set_title("Largest markets outside the United Kingdom")
    save(fig, "country_sales.png")


def plot_purchase_times(sales):
    table = sales.pivot_table(index="DayOfWeek", columns="Hour", values="InvoiceNo",
                              aggfunc="nunique").fillna(0)
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    sns.heatmap(table, cmap="Blues", ax=ax, cbar_kws={"label": "Orders"})
    ax.set_yticklabels([names[i] for i in table.index], rotation=0)
    ax.set_title("When customers buy: orders by weekday and hour")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("")
    save(fig, "purchase_time_heatmap.png")


def plot_predictions(predictions, model_name):
    """Actual versus predicted daily sales on the test period."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [2.2, 1]})
    dates = pd.to_datetime(predictions["Date"]).dt.to_pydatetime()
    axes[0].plot(dates, predictions["Actual"].values, color=BLUE, marker="o",
                 markersize=3, label="Actual")
    axes[0].plot(dates, predictions["Predicted"].values, color=ORANGE, marker="o",
                 markersize=3, label="Predicted")
    axes[0].yaxis.set_major_formatter(FuncFormatter(money))
    axes[0].set_title("Daily sales on the test period: " + model_name)
    axes[0].legend()
    for label in axes[0].get_xticklabels():
        label.set_rotation(45)
    top = max(predictions["Actual"].max(), predictions["Predicted"].max()) * 1.05
    axes[1].scatter(predictions["Actual"], predictions["Predicted"], color=BLUE, s=18)
    axes[1].plot([0, top], [0, top], color=GREY, linestyle="--")
    axes[1].xaxis.set_major_formatter(FuncFormatter(money))
    axes[1].yaxis.set_major_formatter(FuncFormatter(money))
    axes[1].set_title("Points on the line are perfect")
    axes[1].set_xlabel("Actual")
    axes[1].set_ylabel("Predicted")
    save(fig, "sales_prediction.png")


def create_charts(sales, results):
    ensure_output_dirs()
    sns.set_style("whitegrid")
    plot_monthly_trend(results["monthly_sales"])
    plot_top_products(results["top_products_by_revenue"], results["top_products_by_units"])
    plot_categories(results["category_performance"])
    plot_revenue_distribution(sales)
    plot_country(results["country_sales"])
    plot_purchase_times(sales)


if __name__ == "__main__":
    try:
        clean_sales, clean_returns = run_cleaning()
        create_charts(clean_sales, analyse(clean_sales, clean_returns))
    except (IOError, ValueError) as error:
        sys.exit("ERROR: {0}".format(error))
