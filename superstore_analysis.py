"""
Superstore Sales - Data Cleaning + EDA + Power BI preparation
=============================================================

Dataset : https://www.kaggle.com/datasets/vivek468/superstore-dataset-final
Output  : superstore_clean.csv  (ready to import into Power BI)
          charts/*.png          (EDA charts)

Requirements:
    pip install pandas numpy matplotlib seaborn kagglehub

How to run:
    - In VS Code: run cell by cell (each "# %%" block is a cell), or run the whole file:
          python superstore_analysis.py
    - If kagglehub asks you to log in, download the CSV manually from the link above
      and set CSV_PATH below to its location.
"""

# %% [1] Imports & settings
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", 50)

# Set this to your local CSV path to skip the Kaggle download, e.g.
# CSV_PATH = r"C:\Users\you\Downloads\Sample - Superstore.csv"
CSV_PATH = None

OUTPUT_FILE = "superstore_clean.csv"
CHARTS_DIR = "charts"
os.makedirs(CHARTS_DIR, exist_ok=True)


def save_show(name):
    """Save the current figure to charts/ and display it."""
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, f"{name}.png"), dpi=150, bbox_inches="tight")
    plt.show()


# %% [2] Load the data
if CSV_PATH is None:
    import kagglehub

    path = kagglehub.dataset_download("vivek468/superstore-dataset-final")
    CSV_PATH = glob.glob(os.path.join(path, "*.csv"))[0]
print("File:", CSV_PATH)

# The file contains special characters, so try utf-8 first and fall back to latin-1
try:
    df = pd.read_csv(CSV_PATH, encoding="utf-8")
except UnicodeDecodeError:
    df = pd.read_csv(CSV_PATH, encoding="latin-1")

print("Shape (rows, columns):", df.shape)
print(df.head())

# %% [3] First inspection: dtypes, missing values, duplicates
df.info()
print("\n--- Missing values per column ---")
print(df.isna().sum())
print("\nDuplicated rows:", df.duplicated().sum())

# %% [4] Cleaning
# 1) Column names: lowercase, no spaces (Order Date -> order_date)
df.columns = (
    df.columns.str.strip()
    .str.lower()
    .str.replace(r"[\s\-]+", "_", regex=True)
)

# 2) Strip extra whitespace from text columns
for c in df.columns:
    if pd.api.types.is_string_dtype(df[c]):
        df[c] = df[c].str.strip()

# 3) Convert dates to datetime (source format is month/day/year)
for c in ["order_date", "ship_date"]:
    df[c] = pd.to_datetime(df[c], format="mixed", dayfirst=False)

# 4) Postal code must be a 5-character text (leading zeros are lost when read as a number)
df["postal_code"] = (
    df["postal_code"].astype("string")
    .str.replace(r"\.0$", "", regex=True)
    .str.zfill(5)
)

# 5) Remove duplicated rows
before = len(df)
df = df.drop_duplicates()
print("Removed", before - len(df), "duplicated rows")

# 6) Drop row_id (not useful for analysis)
df = df.drop(columns=["row_id"], errors="ignore")

# 7) Sanity checks (all of these should be 0)
print("\n--- Sanity checks (expected: all 0) ---")
print("sales <= 0            :", (df["sales"] <= 0).sum())
print("quantity <= 0         :", (df["quantity"] <= 0).sum())
print("discount outside 0-1  :", (~df["discount"].between(0, 1)).sum())
print("shipped before order  :", (df["ship_date"] < df["order_date"]).sum())
print("total missing values  :", df.isna().sum().sum())
print(df.dtypes)

# Note: negative profit values are real losses, not errors, so they are kept.

# %% [5] Feature engineering (new columns for the dashboard)
df["sales"] = df["sales"].round(2)
df["profit"] = df["profit"].round(2)

df["order_year"] = df["order_date"].dt.year
df["order_month"] = df["order_date"].dt.month  # used to sort month names in Power BI
df["month_name"] = df["order_date"].dt.month_name()
df["quarter"] = "Q" + df["order_date"].dt.quarter.astype(str)

df["shipping_days"] = (df["ship_date"] - df["order_date"]).dt.days
df["profit_margin_pct"] = (df["profit"] / df["sales"] * 100).round(2)
df["profit_status"] = np.where(df["profit"] >= 0, "Profit", "Loss")

df["discount_level"] = pd.cut(
    df["discount"],
    bins=[-0.01, 0, 0.2, 0.4, 1],
    labels=[
        "0 - No Discount",
        "1 - Low (up to 20%)",
        "2 - Medium (up to 40%)",
        "3 - High (over 40%)",
    ],
).astype(str)

print(df.head())

# %% [6] EDA - overall summary
print("Period          :", df["order_date"].min().date(), "->", df["order_date"].max().date())
print("Orders          :", df["order_id"].nunique())
print("Customers       :", df["customer_id"].nunique())
print("Products        :", df["product_id"].nunique())
print("Total sales     :", f"{df['sales'].sum():,.0f}")
print("Total profit    :", f"{df['profit'].sum():,.0f}")
print("Profit margin   :", f"{df['profit'].sum() / df['sales'].sum():.1%}")
print(df[["sales", "quantity", "discount", "profit", "shipping_days"]].describe().round(2))

# %% [7] EDA - sales & profit by category and region
fig, axes = plt.subplots(1, 2, figsize=(13, 4))

(df.groupby("category")[["sales", "profit"]].sum()
   .sort_values("sales", ascending=False)
   .plot(kind="bar", ax=axes[0], title="Sales & Profit by Category", rot=0))

(df.groupby("region")[["sales", "profit"]].sum()
   .sort_values("sales", ascending=False)
   .plot(kind="bar", ax=axes[1], title="Sales & Profit by Region", rot=0))

save_show("01_category_region")

# %% [8] EDA - profit by sub-category (red = loss)
sub = df.groupby("sub_category")["profit"].sum().sort_values()
sub.plot(kind="barh", figsize=(8, 6), title="Total Profit by Sub-Category",
         color=["#d9534f" if v < 0 else "#4c9f70" for v in sub])
save_show("02_subcategory_profit")

# %% [9] EDA - monthly sales trend
monthly = df.set_index("order_date")["sales"].resample("MS").sum()
monthly.plot(figsize=(12, 4), marker="o", title="Monthly Sales Trend")
plt.ylabel("Sales")
save_show("03_monthly_sales")

# %% [10] EDA - effect of discount on profit
disc = df.groupby("discount_level")["profit"].mean()
disc.plot(kind="bar", figsize=(8, 4), rot=15,
          title="Average Profit per Order Line by Discount Level",
          color=["#d9534f" if v < 0 else "#4c9f70" for v in disc])
plt.ylabel("Avg Profit")
save_show("04_discount_vs_profit")

# %% [11] EDA - top 10 states by sales
(df.groupby("state")["sales"].sum()
   .nlargest(10).sort_values()
   .plot(kind="barh", figsize=(8, 5), title="Top 10 States by Sales"))
save_show("05_top_states")

# %% [12] EDA - distributions and correlations
fig, axes = plt.subplots(1, 3, figsize=(17, 4))

sns.histplot(df["sales"], bins=50, ax=axes[0]).set_title("Sales Distribution")
sns.histplot(np.log1p(df["sales"]), bins=50, ax=axes[1]).set_title("Sales Distribution (log scale)")

num = df[["sales", "quantity", "discount", "profit", "shipping_days"]]
sns.heatmap(num.corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=axes[2])
axes[2].set_title("Correlation")

save_show("06_distributions_correlation")

# %% [13] EDA - key findings (computed automatically)
cat_profit = df.groupby("category")["profit"].sum()
sub_profit = df.groupby("sub_category")["profit"].sum()
reg_sales = df.groupby("region")["sales"].sum()

print("Most profitable category   :", cat_profit.idxmax(), f"({cat_profit.max():,.0f})")
print("Least profitable sub-cat   :", sub_profit.idxmin(), f"({sub_profit.min():,.0f})")
print("Top region by sales        :", reg_sales.idxmax(), f"({reg_sales.max():,.0f})")
print("Share of loss-making lines :", f"{(df['profit_status'] == 'Loss').mean():.1%}")
print("Average shipping days      :", round(df["shipping_days"].mean(), 1))
print("Discount vs profit corr.   :", round(df["discount"].corr(df["profit"]), 2))

# %% [14] Export the clean file for Power BI
# utf-8-sig so Power BI reads the file correctly; dates are written as YYYY-MM-DD
df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

check = pd.read_csv(OUTPUT_FILE, dtype={"postal_code": str})
print("Saved:", os.path.abspath(OUTPUT_FILE))
print("Final shape (rows, columns):", check.shape)
print(check.head())
