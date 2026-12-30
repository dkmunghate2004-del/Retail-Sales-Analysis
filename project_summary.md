# Project Summary: Retail Sales Data Analysis and Prediction System

**Domain:** Retail  
**Student:** [Dikeshwar Munghate], [TECOD44], [ Pimpri Chinchwad College of Engineering & Research.]

**Aim.** To analyse a year of real retail transactions, find sales patterns and customer behaviour, and predict daily sales.

**Data.** UCI "Online Retail" (CC BY 4.0): 541,909 transaction lines from a UK online gift retailer, 1 December 2010 to 9 December 2011.

**Method.** Removed duplicates, fees and cancelled orders (519,778 clean sales rows); derived product categories from names; explored trends, products, countries and customers; compared Linear Regression, Ridge Regression and Random Forest against a simple baseline using a chronological train/test split.

**Results.**

- Sales of GBP 9.86 million from 19,651 orders; peak month November 2011 (GBP 1.44 million).
- UK share 84.8%. Repeat customers give 93.5% of identified-customer revenue.
- Top product by revenue: Regency Cakestand 3 Tier.
- Chosen model, Ridge Regression: MAE GBP 11,332, RMSE GBP 16,032, R2 0.24 (baseline MAE GBP 13,881, R2 0.02).

**Conclusion.** Sales are seasonal and depend on repeat customers. The model improves on the baseline but is only a rough guide, because one year of data cannot teach it the Christmas season.

**Limitations.** No cost or profit data; categories are approximate; December 2011 is incomplete.
