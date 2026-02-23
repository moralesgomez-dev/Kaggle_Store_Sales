"""
Exploratory Data Analysis for Store Sales Forecasting.
Plots are saved to outputs/plots/ instead of displayed interactively.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose

matplotlib.use("Agg")

# ── Paths ────────────────────────────────────────────────────────────────────
DATA_PATH  = os.path.join(os.path.dirname(__file__), "..", "DATA")
PLOTS_PATH = os.path.join(os.path.dirname(__file__), "..", "outputs", "plots")
os.makedirs(PLOTS_PATH, exist_ok=True)


def _save(filename):
    """Save current figure to outputs/plots/ and close it."""
    path = os.path.join(PLOTS_PATH, filename)
    plt.savefig(path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  Saved → {path}")


#Data loading 
def load_data():
    print("Loading data...")
    train        = pd.read_csv(os.path.join(DATA_PATH, "train.csv"),        parse_dates=["date"])
    holidays     = pd.read_csv(os.path.join(DATA_PATH, "holidays_events.csv"), parse_dates=["date"])
    oil          = pd.read_csv(os.path.join(DATA_PATH, "oil.csv"),          parse_dates=["date"])
    stores       = pd.read_csv(os.path.join(DATA_PATH, "stores.csv"))
    transactions = pd.read_csv(os.path.join(DATA_PATH, "transactions.csv"), parse_dates=["date"])
    print("Done.\n")
    return train, holidays, oil, stores, transactions


#Quick overview
def quick_overview(train, holidays, oil, stores, transactions):
    print("=== Quick overview ===")
    for name, df in zip(
        ["train", "holidays", "oil", "stores", "transactions"],
        [train, holidays, oil, stores, transactions]
    ):
        print(f"\n--- {name} {df.shape} ---")
        print(df.head())
        print(df.info())


#Column-level exploration
def explore_data(df, name="df"):
    print(f"\n=== explore_data: {name} ===")
    for column in df.columns:
        print(f"\nColumn: {column}")
        print(f"  Datatype      : {df[column].dtype}")
        missing = df[column].isnull().sum()
        print(f"  Missing values: {missing} ({missing / len(df) * 100:.2f}%)")
        print(f"  Unique values : {df[column].nunique()}")

        if df[column].dtype in ["int64", "float64"]:
            print(f"  Stats:\n{df[column].describe()}")
            df[column].hist(bins=30)
            plt.title(f"Histogram of {column}")
            _save(f"hist_{name}_{column}.png")
        else:
            print(f"  Top values:\n{df[column].value_counts().head()}")


#Sales overview
def plot_daily_total_sales(train_panel):
    print("\n[Plot] Daily total sales")
    plt.figure(figsize=(15, 5))
    sns.lineplot(data=train_panel, x="date", y="sales")
    plt.ylabel("Total Sales")
    plt.xlabel("Date")
    plt.title("Daily Total Sales")
    _save("sales_daily_total.png")


def plot_sales_distribution(train_panel):
    print("[Plot] Sales distribution")
    sns.histplot(train_panel["sales"], bins=100)
    plt.xlabel("Sales")
    plt.ylabel("Frequency")
    plt.title("Distribution of Daily Sales")
    _save("sales_distribution.png")

    train_panel["sales_log"] = np.log1p(train_panel["sales"])
    sns.histplot(train_panel["sales_log"], bins=100)
    plt.xlabel("Log-Transformed Sales")
    plt.ylabel("Frequency")
    plt.title("Distribution of Log-Transformed Daily Sales")
    _save("sales_log_distribution.png")


#Calendar analysis
def add_calendar_features(train_panel):
    train_panel["year"]      = train_panel["date"].dt.year
    train_panel["month"]     = train_panel["date"].dt.month
    train_panel["day"]       = train_panel["date"].dt.day
    train_panel["dayofweek"] = train_panel["date"].dt.dayofweek
    train_panel["dayofyear"] = train_panel["date"].dt.dayofyear
    train_panel["weekofyear"]= train_panel["date"].dt.isocalendar().week.astype(int)
    return train_panel


def plot_calendar_patterns(train_panel):
    print("[Plot] Calendar patterns")

    plt.figure(figsize=(16, 6))
    sns.lineplot(data=train_panel, x="dayofyear", y="sales", hue="year", palette="tab10")
    plt.xlabel("Day of Year")
    plt.ylabel("Total Daily Sales")
    plt.title("Daily Sales by Day of Year and Year")
    _save("sales_by_dayofyear.png")

    plt.figure(figsize=(16, 6))
    sns.lineplot(data=train_panel, x="weekofyear", y="sales", hue="year", palette="tab10")
    plt.xlabel("Week of Year")
    plt.ylabel("Total Weekly Sales")
    plt.title("Weekly Sales by Week of Year and Year")
    _save("sales_by_weekofyear.png")

    plt.figure(figsize=(16, 6))
    sns.lineplot(data=train_panel, x="month", y="sales", hue="year", palette="tab10")
    plt.xlabel("Month")
    plt.ylabel("Total Monthly Sales")
    plt.title("Monthly Sales by Month and Year")
    _save("sales_by_month.png")

    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    plt.figure(figsize=(10, 6))
    sns.barplot(data=train_panel, x="dayofweek", y="sales", errorbar=None)
    plt.xlabel("Day of Week")
    plt.ylabel("Average Daily Sales")
    plt.title("Average Daily Sales by Day of Week")
    plt.xticks(ticks=range(7), labels=days)
    _save("sales_by_dayofweek.png")


#Store analysis
def plot_store_analysis(train_panel, stores):
    print("[Plot] Store analysis")
    train_stores = train_panel.merge(stores, on="store_nbr", how="left")

    store_type = train_stores.groupby("type")["sales"].mean().sort_values(ascending=False)
    plt.figure(figsize=(10, 6))
    sns.barplot(x=store_type.index, y=store_type.values)
    plt.xlabel("Store Type")
    plt.ylabel("Average Sales")
    plt.title("Average Sales by Store Type")
    _save("sales_by_store_type.png")

    store_city = train_stores.groupby("city")["sales"].mean().sort_values(ascending=False).head(10)
    plt.figure(figsize=(12, 6))
    sns.barplot(x=store_city.index, y=store_city.values)
    plt.xlabel("City")
    plt.ylabel("Average Sales")
    plt.title("Top 10 Cities by Average Sales")
    plt.xticks(rotation=45)
    _save("sales_top10_cities.png")

    store_state = train_stores.groupby("state")["sales"].mean().sort_values(ascending=False).head(10)
    plt.figure(figsize=(12, 6))
    sns.barplot(x=store_state.index, y=store_state.values)
    plt.xlabel("State")
    plt.ylabel("Average Sales")
    plt.title("Top 10 States by Average Sales")
    plt.xticks(rotation=45)
    _save("sales_top10_states.png")


#Product family analysis
def plot_family_analysis(train_panel, train_raw):
    print("[Plot] Product family analysis")

    family_sales = (
        train_panel.groupby("family")["sales"]
        .agg(["mean", "sum"])
        .sort_values("sum", ascending=False)
    )

    plt.figure(figsize=(12, 6))
    sns.barplot(x=family_sales["sum"], y=family_sales.index)
    plt.ylabel("Product Family")
    plt.xlabel("Total Sales")
    plt.title("Total Sales by Product Family")
    _save("sales_by_family.png")

    print("\nTop 5 Product Families:")
    top_5_families = family_sales.head(5).index.tolist()
    for i, (idx, row) in enumerate(family_sales.head(5).iterrows(), 1):
        print(f"  {i}. {idx}: {row['sum']:,.0f} total, {row['mean']:.2f} avg")

    plt.figure(figsize=(16, 6))
    for family in top_5_families:
        family_data = train_raw[train_raw["family"] == family]
        daily_family_sales = family_data.groupby("date")["sales"].sum().reset_index()
        sns.lineplot(data=daily_family_sales, x="date", y="sales", label=family)
    plt.xlabel("Date")
    plt.ylabel("Total Daily Sales")
    plt.title("Daily Sales of Top 5 Product Families Over Time")
    plt.legend()
    _save("sales_top5_families_overtime.png")


#Oil price analysis
def plot_oil_analysis(train_panel, oil):
    print("[Plot] Oil price analysis")

    plt.figure(figsize=(16, 6))
    sns.lineplot(data=oil, x="date", y="dcoilwtico")
    plt.xlabel("Date")
    plt.ylabel("Oil Price")
    plt.title("Daily Oil Price Over Time")
    _save("oil_price_overtime.png")

    train_daily  = train_panel.groupby("date")["sales"].sum().reset_index()
    oil_daily    = oil.set_index("date").resample("D").ffill().reset_index()
    merged_oil   = train_daily.merge(oil_daily, on="date", how="left").dropna(subset=["dcoilwtico"])

    correlation  = merged_oil["sales"].corr(merged_oil["dcoilwtico"])
    print(f"  Correlation Sales vs Oil Price: {correlation:.4f}")

    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=merged_oil, x="dcoilwtico", y="sales")
    plt.xlabel("Oil Price")
    plt.ylabel("Total Daily Sales")
    plt.title("Sales vs Oil Price")
    _save("sales_vs_oil.png")


#Holiday analysis
def plot_holiday_analysis(train_panel, holidays):
    print("[Plot] Holiday analysis")

    train_daily = train_panel.groupby("date")["sales"].sum().reset_index()

    holidays_flag = (
        holidays[holidays["transferred"] == False]
        .groupby("date")
        .size()
        .rename("is_holiday")
    )
    daily = train_daily.merge(holidays_flag, on="date", how="left")
    daily["is_holiday"] = daily["is_holiday"].fillna(0)

    plt.figure(figsize=(15, 5))
    sns.lineplot(data=daily, x=daily.index, y="sales", label="Sales")
    holiday_days = daily[daily["is_holiday"] == 1]
    sns.lineplot(data=holiday_days, x=holiday_days.index, y="sales", color="red", label="Holiday days")
    plt.title("Total Daily Sales with Holiday Days Highlighted")
    _save("sales_with_holidays.png")


#Rolling averages
def plot_rolling_averages(train_panel):
    print("[Plot] Rolling averages")

    train_panel["rolling_7"] = (
        train_panel
        .groupby(["store_nbr", "family"])["sales"]
        .transform(lambda x: x.rolling(7).mean())
    )
    train_panel["rolling_30"] = (
        train_panel
        .groupby(["store_nbr", "family"])["sales"]
        .transform(lambda x: x.rolling(30).mean())
    )

    plt.figure(figsize=(15, 5))
    sns.lineplot(data=train_panel, x=train_panel.index, y="rolling_7",  label="7 days")
    sns.lineplot(data=train_panel, x=train_panel.index, y="rolling_30", label="30 days")
    plt.title("Rolling Averages of Sales")
    _save("sales_rolling_averages.png")


#Seasonal decomposition
def plot_seasonal_decomposition(train_panel):
    print("[Plot] Seasonal decomposition")

    decomposition = seasonal_decompose(
        train_panel.set_index("date")["sales"],
        model="additive",
        period=365,
    )
    decomposition.plot()
    _save("sales_seasonal_decomposition.png")


#Main
def main():
    print("\n" + "=" * 60)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    train, holidays, oil, stores, transactions = load_data()

    train_panel = (
        train
        .groupby(["store_nbr", "family", "date"])["sales"]
        .sum()
        .reset_index()
        .sort_values("date")
    )

    quick_overview(train, holidays, oil, stores, transactions)

    for name, df in zip(
        ["train_panel", "holidays", "oil", "stores", "transactions"],
        [train_panel, holidays, oil, stores, transactions]
    ):
        explore_data(df, name=name)

    plot_daily_total_sales(train_panel)
    plot_sales_distribution(train_panel)

    train_panel = add_calendar_features(train_panel)
    plot_calendar_patterns(train_panel)

    plot_store_analysis(train_panel, stores)
    plot_family_analysis(train_panel, train_raw=train)
    plot_oil_analysis(train_panel, oil)
    plot_holiday_analysis(train_panel, holidays)
    plot_rolling_averages(train_panel)
    plot_seasonal_decomposition(train_panel)

    print("\n" + "=" * 60)
    print(f"EDA complete. All plots saved to: {PLOTS_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()