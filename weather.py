import pandas as pd
import numpy as np

# ======================================================
# TASK 1: LOAD / CREATE WEATHER DATA
# ======================================================

# Create synthetic dataset (you can replace with your CSV)
dates = pd.date_range("2024-01-01", "2024-03-31")
np.random.seed(0)

df = pd.DataFrame({
    "date": dates,
    "temperature": np.random.normal(25, 5, len(dates)),
    "rainfall": np.random.exponential(3, len(dates)),
    "humidity": np.random.uniform(40, 90, len(dates))
})

# Display information
print("\n--- HEAD ---")
print(df.head())

print("\n--- INFO ---")
print(df.info())

print("\n--- DESCRIBE ---")
print(df.describe())


# Add missing values intentionally
df.loc[5, "temperature"] = np.nan
df.loc[10, "rainfall"] = np.nan


# ======================================================
# TASK 2: CLEANING
# ======================================================

df["date"] = pd.to_datetime(df["date"])
df.fillna(method="ffill", inplace=True)

df = df[["date", "temperature", "rainfall", "humidity"]]


# ======================================================
# TASK 3: NUMPY STATISTICS
# ======================================================

print("\n--- BASIC NUMPY STATS ---")

temps = df["temperature"].to_numpy()
rains = df["rainfall"].to_numpy()
hums  = df["humidity"].to_numpy()

print("Temperature → mean:", np.mean(temps), " min:", np.min(temps), " max:", np.max(temps))
print("Rainfall    → mean:", np.mean(rains), " min:", np.min(rains), " max:", np.max(rains))
print("Humidity    → mean:", np.mean(hums),  " min:", np.min(hums),  " max:", np.max(hums))

monthly = df.resample("M", on="date").mean()
yearly = df.resample("Y", on="date").mean()

print("\n--- MONTHLY MEANS ---")
print(monthly)

print("\n--- YEARLY MEANS ---")
print(yearly)


# ======================================================
# TASK 4: ASCII VISUAL SUMMARIES
# ======================================================

# Temperature Trend ASCII Line
def ascii_line(series, label):
    print("\nASCII Trend for:", label)
    scaled = (series - series.min()) / (series.max() - series.min() + 1e-9)
    for i, val in enumerate(scaled):
        print(series.index[i].strftime("%Y-%m-%d"), "|" + "#" * int(val * 50))

ascii_line(df.set_index("date")["temperature"], "Daily Temperature")
ascii_line(df.set_index("date")["rainfall"], "Daily Rainfall")
ascii_line(df.set_index("date")["humidity"], "Daily Humidity")


# ======================================================
# TASK 5: GROUPING & AGGREGATION
# ======================================================

season_map = {
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Spring", 4: "Spring", 5: "Spring",
    6: "Summer", 7: "Summer", 8: "Summer",
    9: "Autumn", 10: "Autumn", 11: "Autumn"
}

df["season"] = df["date"].dt.month.map(season_map)

season_stats = df.groupby("season").mean()
print("\n--- SEASONAL AVERAGES ---")
print(season_stats)


# ======================================================
# TASK 6: EXPORT
# ======================================================

df.to_csv("cleaned_weather_data.csv", index=False)

print("\nExport complete!")
print("Saved cleaned_weather_data.csv")
print("ASCII plots printed above (no matplotlib used).")
