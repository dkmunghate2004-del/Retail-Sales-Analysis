from __future__ import print_function

import os
import re
import sys

import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
CHARTS_DIR = os.path.join(BASE_DIR, "outputs", "charts")
REPORTS_DIR = os.path.join(BASE_DIR, "outputs", "reports")

COLUMNS = ["InvoiceNo", "StockCode", "Description", "Quantity",
           "InvoiceDate", "UnitPrice", "CustomerID", "Country"]

CATEGORY_RULES = [
    ("Christmas & Seasonal", "CHRISTMAS|XMAS|ADVENT|EASTER|HALLOWEEN|SANTA|REINDEER|SNOW"),
    # Phrases that the broader word lists below would otherwise misplace.
    ("Home Decor", "DOORMAT|BUNTING"),
    ("Kitchen & Dining", "JAM MAKING|BREAD BIN|CAKE CASES"),
    ("Bags & Storage", "BAG|BAGS|SHOPPER|BOX|BOXES|BASKET|STORAGE|CASE|TIN|TINS|CHEST|"
                       "DRAWER|CABINET|HOLDALL|JAR|JARS"),
    ("Lighting & Candles", "CANDLE|CANDLES|T-LIGHT|T-LIGHTS|LIGHT|LIGHTS|LANTERN|LAMP|INCENSE"),
    ("Kitchen & Dining", "MUG|CUP|TEACUP|PLATE|BOWL|BOWLS|TEA|TEAPOT|COFFEE|CAKE|CAKESTAND|"
                         "BAKING|SPOON|CUTLERY|JUG|BOTTLE|GLASS|NAPKIN|NAPKINS|LUNCH|KITCHEN|"
                         "APRON|TRAY|MOULDS|SCALES"),
    ("Stationery & Craft", "CARD|CARDS|WRAP|PAPER|PENCIL|PENCILS|PEN|NOTEBOOK|STICKER|"
                           "STICKERS|CHALK|CRAFT|STAMP|RIBBON|RIBBONS|TAPE|JOURNAL|PAINT|"
                           "MEMOBOARD|MEMO BOARD|BLACK BOARD"),
    ("Toys & Games", "TOY|GAME|DOLL|DOLLY|PUZZLE|GLIDERS|PLAYHOUSE|SKIPPING|SPACEBOY|"
                     "SKITTLES|ROUNDERS|CROQUET|BUILDING BLOCK"),
    ("Jewellery & Accessories", "NECKLACE|BRACELET|EARRINGS|RING|BROOCH|CHARM|PURSE|HAIR|"
                                "SCARF|UMBRELLA|HAND WARMER|LIP GLOSS|FAN"),
    ("Garden & Outdoor", "GARDEN|GARDENERS|PLANT|SEED|SEEDS|FLOWER POT|PARASOL|PICNIC|"
                         "BIRDHOUSE|BIRD HOUSE"),
    ("Home Decor", "HEART|FRAME|SIGN|CLOCK|HOOK|HANGER|HOLDER|DECORATION|ORNAMENT|RACK|"
                   "MIRROR|CUSHION|VASE"),
]


def ensure_output_dirs():
    for folder in (CHARTS_DIR, REPORTS_DIR):
        if not os.path.isdir(folder):
            os.makedirs(folder)


def load_data(path=None):
    """Load the raw data from data/ (CSV, gzipped CSV or the original Excel)."""
    if path is None:
        names = ["retail_sales.csv", "retail_sales.csv.gz", "Online Retail.xlsx"]
        found = [os.path.join(DATA_DIR, n) for n in names
                 if os.path.isfile(os.path.join(DATA_DIR, n))]
        if not found:
            raise IOError(
                "Dataset not found. Put retail_sales.csv (or the UCI file "
                "'Online Retail.xlsx') in " + DATA_DIR + ". See README.md.")
        path = found[0]

    text_cols = {"InvoiceNo": str, "StockCode": str}
    if path.lower().endswith(".xlsx"):
        df = pd.read_excel(path, dtype=text_cols)
    else:
        df = pd.read_csv(path, dtype=text_cols, encoding="utf-8")

    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("Missing columns in dataset: " + ", ".join(missing))
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    return df


def inspect_data(df):
    """Print dataset information and return it as text."""
    lines = [
        "RAW DATA OVERVIEW",
        "Rows: {0}   Columns: {1}".format(df.shape[0], df.shape[1]),
        "",
        "Data types:", df.dtypes.to_string(),
        "",
        "First five records:", df.head().to_string(index=False),
        "",
        "Missing values per column:", df.isnull().sum().to_string(),
        "",
        "Duplicate rows: {0}".format(int(df.duplicated().sum())),
    ]
    text = "\n".join(lines)
    print(text)
    return text


def assign_category(description):
    for name, words in CATEGORY_RULES:
        if re.search(r"\b(" + words + r")\b", description):
            return name
    return "Other"


def find_reversed_sales(sales, cancels):
    """Pair each cancellation with the earlier sale that it fully reverses.

    A pair has the same customer, product, price and quantity. Returns the
    index labels of the matched sales and of the matched cancellations.
    """
    keys = ["CustomerID", "StockCode", "UnitPrice", "Quantity"]
    wanted = cancels[cancels["CustomerID"] != 0].copy()
    wanted["Quantity"] = -wanted["Quantity"]

    candidates = sales[sales["CustomerID"].isin(wanted["CustomerID"]) &
                       sales["StockCode"].isin(wanted["StockCode"])]
    open_sales = {}
    for row in candidates.sort_values("InvoiceDate", kind="mergesort").itertuples():
        key = tuple(getattr(row, k) for k in keys)
        open_sales.setdefault(key, []).append((row.InvoiceDate, row.Index))

    matched_sales, matched_cancels = [], []
    for row in wanted.sort_values("InvoiceDate", kind="mergesort").itertuples():
        stack = open_sales.get(tuple(getattr(row, k) for k in keys), [])
        # Take the most recent sale made before the cancellation.
        for i in range(len(stack) - 1, -1, -1):
            if stack[i][0] <= row.InvoiceDate:
                matched_sales.append(stack.pop(i)[1])
                matched_cancels.append(row.Index)
                break
    return matched_sales, matched_cancels


def clean_data(raw):
    """Clean the raw data.

    Returns (sales, returns, log):
      sales   - valid completed product sales, with derived columns
      returns - cancellations that could not be paired with an original sale
      log     - list of (step, rows affected)
    """
    log = [("Raw rows", len(raw))]

    # 1. Exact duplicate records
    df = raw.drop_duplicates().copy()
    log.append(("Exact duplicate rows removed", len(raw) - len(df)))

    # 2. Missing descriptions: reuse the product's most common description
    missing = df["Description"].isnull()
    log.append(("Missing descriptions handled", int(missing.sum())))
    counts = (df.dropna(subset=["Description"])
              .groupby(["StockCode", "Description"]).size()
              .reset_index(name="n")
              .sort_values(["n", "Description"], ascending=[False, True]))
    names = counts.drop_duplicates("StockCode").set_index("StockCode")["Description"]
    df.loc[missing, "Description"] = df.loc[missing, "StockCode"].map(names)
    df["Description"] = df["Description"].fillna("UNKNOWN").str.strip().str.upper()

    # 3. Missing customer IDs: keep the sale (real revenue), mark as 0
    log.append(("Missing CustomerID set to 0 (unknown)", int(df["CustomerID"].isnull().sum())))
    df["CustomerID"] = df["CustomerID"].fillna(0).astype("int64")
    df["StockCode"] = df["StockCode"].str.strip().str.upper()

    # 4. Keep merchandise only (product codes start with five digits)
    is_product = df["StockCode"].str.match(r"\d{5}")
    log.append(("Non-product rows removed (postage, fees, manual entries)",
                int((~is_product).sum())))
    df = df[is_product]

    # 5. Separate cancellations, then drop non-positive quantity or price
    is_cancel = df["InvoiceNo"].str.upper().str.startswith("C")
    cancels = df[is_cancel & (df["Quantity"] < 0)].copy()
    log.append(("Cancellation rows set aside", int(is_cancel.sum())))
    df = df[~is_cancel]
    valid = (df["Quantity"] > 0) & (df["UnitPrice"] > 0)
    log.append(("Rows with non-positive quantity/price removed", int((~valid).sum())))
    df = df[valid]

    # 6. Remove sales that were later cancelled in full
    matched_sales, matched_cancels = find_reversed_sales(df, cancels)
    log.append(("Sales removed because they were later cancelled", len(matched_sales)))
    df = df.drop(matched_sales).copy()
    returns = cancels.drop(matched_cancels).copy()
    returns["ReturnValue"] = -returns["Quantity"] * returns["UnitPrice"]

    # 7. Derived columns
    df["Quantity"] = df["Quantity"].astype("int64")
    df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]
    df["Date"] = df["InvoiceDate"].dt.normalize()
    df["Year"] = df["InvoiceDate"].dt.year
    df["Month"] = df["InvoiceDate"].dt.strftime("%Y-%m")
    df["DayOfWeek"] = df["InvoiceDate"].dt.dayofweek
    df["Hour"] = df["InvoiceDate"].dt.hour
    categories = dict((d, assign_category(d)) for d in df["Description"].unique())
    df["Category"] = df["Description"].map(categories)
    log.append(("Clean sales rows", len(df)))
    return df.reset_index(drop=True), returns.reset_index(drop=True), log


def run_cleaning():
    """Load, inspect and clean the data; write the data quality report."""
    ensure_output_dirs()
    raw = load_data()
    overview = inspect_data(raw)
    sales, returns, log = clean_data(raw)
    steps = "\n".join("{0:<60}{1:>9}".format(step, n) for step, n in log)
    print("\nCLEANING STEPS\n" + steps)
    with open(os.path.join(REPORTS_DIR, "data_quality_report.txt"), "w") as handle:
        handle.write(overview + "\n\nCLEANING STEPS\n" + steps + "\n")
    return sales, returns


if __name__ == "__main__":
    try:
        run_cleaning()
    except (IOError, ValueError) as error:
        sys.exit("ERROR: {0}".format(error))
