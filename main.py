import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from data_analysis import run_analysis          # noqa: E402
from data_cleaning import run_cleaning          # noqa: E402
from sales_prediction import run_prediction     # noqa: E402
from visualization import create_charts         # noqa: E402


def main():
    try:
        print("=== 1/4 Data collection and cleaning ===")
        sales, returns = run_cleaning()
        print("\n=== 2/4 Exploratory data analysis ===")
        results = run_analysis(sales, returns)
        print("\n=== 3/4 Visualisation ===")
        create_charts(sales, results)
        print("\n=== 4/4 Sales prediction ===")
        run_prediction(sales)
    except (IOError, ValueError) as error:
        sys.exit("ERROR: {0}".format(error))
    print("\nDone. See outputs/charts/ and outputs/reports/.")


if __name__ == "__main__":
    main()
