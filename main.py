import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

sns.set_theme(style="whitegrid", palette="viridis")
plt.rcParams["figure.dpi"] = 300
plt.rcParams["font.size"] = 11

DATA_PATH = "data/ds_salaries.csv"
CHARTS_DIR = "charts"
os.makedirs(CHARTS_DIR, exist_ok=True)


def load_and_clean_data(filepath: str) -> pd.DataFrame:
    """ЕТАП 1: Data Cleaning"""
    print(" 1. DATA CLEANING ")
    df = pd.read_csv(filepath)
    initial_rows = len(df)
    print(f"Початкова кількість записів: {initial_rows}")

    df = df.drop_duplicates()
    required_cols = ["experience_level", "job_title", "salary_in_usd", "remote_ratio", "company_location", "company_size"]
    df = df.dropna(subset=[col for col in required_cols if col in df.columns])

    if "employment_type" in df.columns:
        df = df[df["employment_type"] == "FT"]

    df = df[(df["salary_in_usd"] >= 15000) & (df["salary_in_usd"] <= 450000)]

    exp_map = {"EN": "Junior (Entry)", "MI": "Middle", "SE": "Senior", "EX": "Lead / Executive"}
    df["experience_label"] = df["experience_level"].map(exp_map).fillna(df["experience_level"])

    remote_map = {0: "On-site (Офіс)", 50: "Hybrid (Гібрид)", 100: "Remote (Віддалено)"}
    df["work_format"] = df["remote_ratio"].map(remote_map).fillna("Other")

    top_countries = df["company_location"].value_counts().nlargest(5).index
    df["location_grouped"] = df["company_location"].apply(lambda x: x if x in top_countries else "Other")

    cleaned_rows = len(df)
    print(f"Після очищення: {cleaned_rows} (видалено {initial_rows - cleaned_rows} шумних рядків)\n")
    return df


if __name__ == "__main__":
    cleaned_df = load_and_clean_data(DATA_PATH)