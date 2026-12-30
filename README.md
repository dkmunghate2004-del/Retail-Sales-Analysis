# Retail Sales Data Analysis and Prediction System

A college data science project on real transaction data from a UK online gift retailer: cleaning, exploratory analysis, visualisation and daily sales prediction.

## 1. Project overview

The pipeline loads 541,909 transaction rows, cleans them, analyses sales by time, product, category, country and customer, saves seven charts, and trains regression models that predict a trading day's total sales. One command, `python main.py`, runs everything.

## 2. Problem statement

A retailer needs to know what sells, when it sells, who buys, and roughly how much it will sell next, so that it can plan stock, staffing and marketing.

## 3. Objectives

- Clean a real, messy retail dataset.
- Find sales trends and purchasing patterns.
- Compare products and categories.
- Predict daily sales and evaluate the prediction honestly.

## 4. Technologies used

Python (3.5 compatible), NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn, Jupyter Notebook (optional), Spyder, GitHub.

## 5. Dataset

**Online Retail**, UCI Machine Learning Repository, licensed CC BY 4.0.

> Chen, D. (2015). Online Retail [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33

Source page: https://archive.ics.uci.edu/dataset/352/online+retail

It covers 1 December 2010 to 9 December 2011. `data/retail_sales.csv` (about 47 MB) was converted from the copy in the R package https://github.com/allanvc/onlineretail, which states it is included with the donor's permission. Its row count (541,909) matches the UCI page; it was not compared cell by cell with the UCI Excel file.

**To download it yourself:** download the zip from the UCI page, extract `Online Retail.xlsx` into `data/`, and remove or rename `retail_sales.csv`. The program then reads the Excel file (slower). `data/retail_sales.csv.gz` is also accepted.

| Column | Meaning |
|---|---|
| InvoiceNo | Order number; a leading `C` marks a cancellation |
| StockCode | Product code |
| Description | Product name |
| Quantity | Units on the line (negative for returns) |
| InvoiceDate | Date and time of the transaction |
| UnitPrice | Price per unit in pounds sterling |
| CustomerID | Customer number (often missing) |
| Country | Customer's country |

Columns created during cleaning: `TotalPrice` (Quantity x UnitPrice), `Date`, `Year`, `Month`, `DayOfWeek`, `Hour`, `Category`.

**Limitations:** there is no cost or **profit** column, so profitability is not analysed. There is no **category** column either; categories here are derived from keywords in the product name and are approximate.

## 6. Repository structure

```
Retail-Sales-Analysis/
|-- data/retail_sales.csv
|-- notebooks/exploratory_data_analysis.ipynb
|-- src/
|   |-- data_cleaning.py      load, inspect, clean
|   |-- data_analysis.py      exploratory analysis
|   |-- visualization.py      charts
|   `-- sales_prediction.py   machine learning
|-- outputs/charts/           PNG charts
|-- outputs/reports/          text and CSV results, project summary
|-- main.py
|-- requirements.txt
|-- .gitignore
|-- LICENSE
`-- README.md
```

## 7. Installation

```bash
git clone <your-repository-url>
cd Retail-Sales-Analysis
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

**Python 3.5 notes:** 3.5 and the pinned libraries are end-of-life. Old pip may have trouble reaching or choosing packages; `python -m pip install "pip<21"` helps. Current Spyder and Jupyter releases do not run on 3.5, so use an old Spyder that shipped with your 3.5 installation, or use a newer Python (the same code runs on 3.13).

## 8. How to run

- **Terminal:** `python main.py`
- **Spyder:** open `main.py` and press F5.
- **One stage:** for example `python src/data_analysis.py` (each script loads and cleans the data first).
- **Notebook:** `jupyter notebook notebooks/exploratory_data_analysis.ipynb`

**Tested:** the scripts were run on Python 3.5.5 (clean install from `requirements.txt`) and on Python 3.13 with current libraries, on Linux. The notebook was run on 3.13. Spyder and Windows were not tested.

## 9. Implementation

| Cleaning step | Rows |
|---|---|
| Raw rows | 541,909 |
| Exact duplicates removed | 5,268 |
| Missing descriptions handled | 1,454 |
| Missing CustomerID kept and marked 0 | 135,037 |
| Non-product lines removed (postage, fees, manual entries) | 2,989 |
| Cancellation rows set aside | 8,668 |
| Non-positive quantity or price removed | 2,480 |
| Sales removed because they were later cancelled in full | 2,726 |
| **Clean sales rows** | **519,778** |

A sale is treated as cancelled when a later cancellation has the same customer, product, price and quantity. Cancellations with no such match (partial returns, or returns of earlier sales) total GBP 89,927 and are reported separately.

## 10. Visualisation results

![Monthly sales](outputs/charts/monthly_sales_trend.png)
![Products](outputs/charts/product_sales_comparison.png)
![Categories](outputs/charts/category_sales_distribution.png)
![Revenue distribution](outputs/charts/revenue_distribution.png)
![Countries](outputs/charts/country_sales.png)
![Purchase times](outputs/charts/purchase_time_heatmap.png)
![Prediction](outputs/charts/sales_prediction.png)

## 11. Machine learning methodology

- **Target:** total sales of one trading day, predicted using only earlier information.
- **Features:** previous day's sales, averages of the last 6 and 24 trading days, sales on the last same weekday, weekday, and days since the start.
- **Split:** chronological. Train: 224 days (9 Jan to 4 Oct 2011). Test: 57 days (5 Oct to 9 Dec 2011). A random split would let the model learn from the future.
- **Models:** Linear Regression, Ridge Regression, Random Forest, and a baseline ("same as the last same weekday").
- **Selection:** lowest RMSE in 5-fold time-series cross-validation on the training data only.

## 12. Model evaluation (test period)

| Model | CV RMSE | MAE | MSE | RMSE | R2 |
|---|---|---|---|---|---|
| Baseline | - | 13,881 | 330,608,380 | 18,183 | 0.02 |
| Linear Regression | 12,728 | 11,227 | 254,795,918 | 15,962 | 0.24 |
| **Ridge Regression (chosen)** | **11,772** | 11,332 | 257,030,815 | 16,032 | 0.24 |
| Random Forest | 11,977 | 12,570 | 280,067,419 | 16,735 | 0.17 |

In simple words: Ridge misses a day's sales by about GBP 11,300 on average, about 23% of an average test day. That is 18% better than the baseline, but R2 of 0.24 means most of the daily variation is still unexplained. It tends to under-predict the large pre-Christmas days, which it had never seen. Linear Regression scored slightly better on the test data, but Ridge was kept because the choice must be made before looking at test results. Actual and predicted values are in `outputs/reports/predictions.csv`.

## 13. Key findings

- Total product sales: **GBP 9.86 million** from 19,651 orders (about GBP 9.77 million after unpaired returns).
- Average order GBP 501.80, median GBP 301.20: a few large wholesale orders raise the average.
- Sales climbed from September and peaked in **November 2011 (GBP 1.44 million)**.
- **Regency Cakestand 3 Tier** earned the most (GBP 170,268); **Small Popcorn Holder** sold the most units (56,676).
- Bags & Storage (23.6%), Home Decor (19.9%) and Kitchen & Dining (18.4%) lead the derived categories; 12.5% is "Other".
- The UK gives 84.8% of sales, followed by the Netherlands and EIRE.
- 65.3% of identified customers ordered more than once and they give 93.5% of identified-customer revenue. The top 20% give 73.8%.
- Thursday is the strongest day, the 10:00-15:59 hours dominate, and there are no Saturday sales in the data.

**Suggestions:** build stock before September; look after repeat and wholesale customers; keep top sellers available.

Yearly comparison: the data has only part of December 2010 and 2011 up to 9 December, so no year-on-year growth figure can be given.

## 14. Conclusion

Cleaning mattered: duplicates, fees and cancelled orders would otherwise distort totals and product rankings. Sales are strongly seasonal, concentrated in the UK and dependent on repeat customers. A simple regression beats the naive rule but is only a rough guide with one year of history.

## 15. Future scope

- Use the two-year "Online Retail II" dataset so the model can learn the Christmas season.
- Add holiday and promotion features.
- Forecast individual products for stock planning.
- Segment customers with RFM clustering.
- Analyse profit if cost data becomes available.

## 16. Author

- **Name:** [Your Name]
- **Roll number:** [Your Roll Number]
- **College:** [Your College]
- **Course:** [Your Course]
- **GitHub:** [Your Profile URL]

Code licence: MIT (see `LICENSE`). Dataset: CC BY 4.0, credited above.
