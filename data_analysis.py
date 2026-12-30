from __future__ import print_function

import os
import sys

import pandas as pd

from data_cleaning import REPORTS_DIR, ensure_output_dirs, run_cleaning

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def analyse(sales, returns):
    """Return a dictionary of headline figures and summary tables."""
    invoices = sales.groupby("InvoiceNo")["TotalPrice"].sum()

    monthly = sales.groupby("Month").agg({"TotalPrice": "sum", "Quantity": "sum",
                                          "InvoiceNo": "nunique", "Date": "nunique"})
    monthly = monthly.rename(columns={"TotalPrice": "Revenue", "Quantity": "Units",
                                      "InvoiceNo": "Orders", "Date": "TradingDays"})
    monthly["RevenuePerTradingDay"] = monthly["Revenue"] / monthly["TradingDays"]
    monthly = monthly[["Revenue", "Units", "Orders", "TradingDays", "RevenuePerTradingDay"]]

    yearly = sales.groupby("Year").agg({"TotalPrice": "sum", "InvoiceNo": "nunique",
                                        "Date": "nunique"})
    yearly = yearly.rename(columns={"TotalPrice": "Revenue", "InvoiceNo": "Orders",
                                    "Date": "TradingDays"})[["Revenue", "Orders", "TradingDays"]]

    products = sales.groupby("StockCode").agg({"Description": "first", "Quantity": "sum",
                                               "TotalPrice": "sum"})
    products = products.rename(columns={"Quantity": "Units", "TotalPrice": "Revenue"})
    products = products[["Description", "Units", "Revenue"]]

    category = sales.groupby("Category").agg({"TotalPrice": "sum", "Quantity": "sum",
                                              "StockCode": "nunique"})
    category = category.rename(columns={"TotalPrice": "Revenue", "Quantity": "Units",
                                        "StockCode": "Products"})[["Revenue", "Units", "Products"]]
    category["SharePercent"] = 100.0 * category["Revenue"] / category["Revenue"].sum()
    category = category.sort_values("Revenue", ascending=False)

    country = sales.groupby("Country")["TotalPrice"].sum().sort_values(ascending=False)
    weekday = sales.groupby("DayOfWeek")["TotalPrice"].sum()
    weekday.index = [WEEKDAYS[i] for i in weekday.index]
    hourly = sales.groupby("Hour")["TotalPrice"].sum()

    # Customer behaviour (only rows with a known customer)
    known = sales[sales["CustomerID"] != 0]
    customers = known.groupby("CustomerID").agg({"InvoiceNo": "nunique", "TotalPrice": "sum",
                                                 "InvoiceDate": "max"})
    customers = customers.rename(columns={"InvoiceNo": "Orders", "TotalPrice": "Revenue",
                                          "InvoiceDate": "LastPurchase"})
    end = sales["InvoiceDate"].max()
    customers["DaysSinceLastPurchase"] = (end - customers["LastPurchase"]).dt.days
    customers = customers[["Orders", "Revenue", "DaysSinceLastPurchase"]]
    customers = customers.sort_values("Revenue", ascending=False)

    repeat = customers["Orders"] > 1
    top_count = max(1, int(round(0.2 * len(customers))))
    total = sales["TotalPrice"].sum()
    returned = returns["ReturnValue"].sum()

    metrics = [
        ("First sale", sales["InvoiceDate"].min().strftime("%Y-%m-%d")),
        ("Last sale", end.strftime("%Y-%m-%d")),
        ("Total sales (GBP)", round(total, 2)),
        ("Unpaired returns (GBP)", round(returned, 2)),
        ("Sales net of unpaired returns (GBP)", round(total - returned, 2)),
        ("Orders", len(invoices)),
        ("Average order value (GBP)", round(invoices.mean(), 2)),
        ("Median order value (GBP)", round(invoices.median(), 2)),
        ("Average sales line value (GBP)", round(sales["TotalPrice"].mean(), 2)),
        ("Average sales per trading day (GBP)",
         round(total / sales["Date"].nunique(), 2)),
        ("Units sold", int(sales["Quantity"].sum())),
        ("Products", sales["StockCode"].nunique()),
        ("Identified customers", len(customers)),
        ("Repeat customers (%)", round(100.0 * repeat.mean(), 1)),
        ("Revenue share of repeat customers (%)",
         round(100.0 * customers.loc[repeat, "Revenue"].sum() / customers["Revenue"].sum(), 1)),
        ("Revenue share of top 20% customers (%)",
         round(100.0 * customers["Revenue"].iloc[:top_count].sum() / customers["Revenue"].sum(), 1)),
        ("Sales with unknown customer (%)",
         round(100.0 * (1 - known["TotalPrice"].sum() / total), 1)),
        ("United Kingdom share of sales (%)",
         round(100.0 * country.get("United Kingdom", 0) / total, 1)),
    ]

    return {
        "metrics": metrics,
        "monthly_sales": monthly,
        "yearly_sales": yearly,
        "top_products_by_revenue": products.sort_values("Revenue", ascending=False).head(15),
        "top_products_by_units": products.sort_values("Units", ascending=False).head(15),
        "category_performance": category,
        "country_sales": country.to_frame("Revenue").head(10),
        "weekday_sales": weekday.to_frame("Revenue"),
        "hourly_sales": hourly.to_frame("Revenue"),
        "top_customers": customers.head(15),
    }


def save_reports(results):
    ensure_output_dirs()
    pd.options.display.float_format = "{:,.2f}".format
    lines = ["SALES ANALYSIS SUMMARY", ""]
    lines += ["{0:<42}{1}".format(k, v) for k, v in results["metrics"]]
    lines += ["", "Profit: not analysed. The dataset has no cost or profit column,",
              "so products are ranked by revenue and units sold.",
              "Categories are derived from product descriptions (keyword rules).",
              "The data ends on 9 December 2011, so December 2011 is incomplete."]
    for name, table in results.items():
        if name == "metrics":
            continue
        table.to_csv(os.path.join(REPORTS_DIR, name + ".csv"))
        lines += ["", name.replace("_", " ").upper(), table.to_string()]
    text = "\n".join(lines)
    with open(os.path.join(REPORTS_DIR, "analysis_summary.txt"), "w") as handle:
        handle.write(text + "\n")
    print(text)
    pd.reset_option("display.float_format")


def run_analysis(sales, returns):
    results = analyse(sales, returns)
    save_reports(results)
    return results


if __name__ == "__main__":
    try:
        run_analysis(*run_cleaning())
    except (IOError, ValueError) as error:
        sys.exit("ERROR: {0}".format(error))
