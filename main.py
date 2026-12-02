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

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 300
plt.rcParams["font.size"] = 11

DATA_PATH = "data/ds_salaries.csv"
CHARTS_DIR = "charts"
os.makedirs(CHARTS_DIR, exist_ok=True)


def load_and_clean_data(filepath: str) -> pd.DataFrame:
    """STAGE 1: Data Cleaning"""
    print(" 1. DATA CLEANING ")
    df = pd.read_csv(filepath)
    initial_rows = len(df)
    print(f"Initial records: {initial_rows}")

    df = df.drop_duplicates()
    required_cols = ["experience_level", "job_title", "salary_in_usd", "remote_ratio", "company_location", "company_size"]
    df = df.dropna(subset=[col for col in required_cols if col in df.columns])

    if "employment_type" in df.columns:
        df = df[df["employment_type"] == "FT"]

    df = df[(df["salary_in_usd"] >= 15000) & (df["salary_in_usd"] <= 450000)]

    exp_map = {
        "EN": "Junior (Entry)",
        "MI": "Middle",
        "SE": "Senior",
        "EX": "Lead / Executive"
    }
    df["experience_label"] = df["experience_level"].map(exp_map).fillna(df["experience_level"])

    remote_map = {
        0: "On-site",
        50: "Hybrid",
        100: "Remote"
    }
    df["work_format"] = df["remote_ratio"].map(remote_map).fillna("Other")

    top_countries = df["company_location"].value_counts().nlargest(5).index
    df["location_grouped"] = df["company_location"].apply(lambda x: x if x in top_countries else "Other")

    cleaned_rows = len(df)
    print(f"Cleaned records: {cleaned_rows} (removed {initial_rows - cleaned_rows} noisy rows)\n")
    return df


def create_visualizations(df: pd.DataFrame) -> None:
    """STAGE 2: Visualization (English charts for slides)"""
    print(" 2. VISUALIZATION ")

    plt.figure(figsize=(9, 5))
    order = ["Junior (Entry)", "Middle", "Senior", "Lead / Executive"]
    existing_order = [lvl for lvl in order if lvl in df["experience_label"].unique()]
    sns.boxplot(
        data=df,
        x="experience_label",
        y="salary_in_usd",
        hue="experience_label",
        order=existing_order,
        palette="Blues",
        legend=False
    )
    plt.title("Annual IT Salary Distribution by Experience Level (USD)", fontsize=14, fontweight="bold", pad=15)
    plt.xlabel("Experience Level", fontsize=12)
    plt.ylabel("Annual Salary (USD)", fontsize=12)
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/1_salary_by_experience.png")
    plt.close()

    plt.figure(figsize=(8, 5))
    format_salary = df.groupby("work_format")["salary_in_usd"].median().sort_values(ascending=False).reset_index()
    ax = sns.barplot(
        data=format_salary,
        x="work_format",
        y="salary_in_usd",
        hue="work_format",
        palette="crest",
        legend=False
    )
    for p in ax.patches:
        ax.annotate(
            f"${p.get_height():,.0f}",
            (p.get_x() + p.get_width() / 2., p.get_height()),
            ha="center", va="bottom", fontweight="bold", fontsize=11
        )
    plt.title("Median Annual Salary by Work Format", fontsize=14, fontweight="bold", pad=15)
    plt.xlabel("Work Format", fontsize=12)
    plt.ylabel("Median Salary (USD)", fontsize=12)
    plt.ylim(0, format_salary["salary_in_usd"].max() * 1.15)
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/2_salary_by_work_format.png")
    plt.close()

    plt.figure(figsize=(10, 5))
    top_roles = (
        df.groupby("job_title")["salary_in_usd"]
        .agg(["count", "median"])
        .query("count >= 5")
        .sort_values(by="median", ascending=False)
        .head(7)
        .reset_index()
    )
    sns.barplot(
        data=top_roles,
        y="job_title",
        x="median",
        hue="job_title",
        palette="viridis",
        legend=False
    )
    plt.title("Top 7 Highest-Paying IT Roles by Median Salary (USD)", fontsize=14, fontweight="bold", pad=15)
    plt.xlabel("Median Annual Salary (USD)", fontsize=12)
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/3_top_job_titles.png")
    plt.close()

    print(f"First 3 charts saved to '{CHARTS_DIR}/'\n")


def train_and_evaluate_models(df: pd.DataFrame) -> None:
    """STAGE 3: Modeling (Training & Evaluating ML Models)"""
    print(" 3. MODELING ")
    features = ["experience_level", "work_format", "location_grouped", "company_size"]
    X = df[features]
    y = df["salary_in_usd"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    preprocessor = ColumnTransformer(
        transformers=[("cat", OneHotEncoder(handle_unknown="ignore"), features)]
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=150, max_depth=8, random_state=42)
    }

    for name, regressor in models.items():
        pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", regressor)])
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)

        mae = mean_absolute_error(y_test, preds)
        r2 = r2_score(y_test, preds)
        print(f"Model: {name:18} | MAE: ${mae:,.0f} | R²: {r2:.2f}")

    rf_pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", models["Random Forest"])])
    rf_pipeline.fit(X_train, y_train)
    rf_model = rf_pipeline.named_steps["model"]

    encoded_cols = rf_pipeline.named_steps["preprocessor"].get_feature_names_out()
    clean_names = [
        c.replace("cat__", "")
        .replace("location_grouped_", "Country: ")
        .replace("experience_level_", "Grade: ")
        .replace("work_format_", "Format: ")
        .replace("company_size_", "Company Size: ")
        for c in encoded_cols
    ]
    importances = pd.Series(rf_model.feature_importances_, index=clean_names).sort_values(ascending=False).head(8)

    plt.figure(figsize=(9, 5))
    sns.barplot(
        x=importances.values * 100,
        y=importances.index,
        hue=importances.index,
        palette="magma",
        legend=False
    )
    plt.title("Key Drivers of IT Salary (Feature Importance)", fontsize=14, fontweight="bold", pad=15)
    plt.xlabel("Contribution to Salary Prediction (%)", fontsize=12)
    plt.ylabel("Factor", fontsize=12)
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/4_feature_importance.png")
    plt.close()
    print(f"Feature importance chart saved to '{CHARTS_DIR}/4_feature_importance.png'\n")


def generate_storytelling_summary(df: pd.DataFrame) -> None:
    """STAGE 4: Storytelling (Key Business Metrics)"""
    print(" 4. STORYTELLING SUMMARY ")
    medians = df.groupby("experience_label")["salary_in_usd"].median()
    if "Junior (Entry)" in medians and "Senior" in medians:
        growth = ((medians["Senior"] - medians["Junior (Entry)"]) / medians["Junior (Entry)"]) * 100
        print(f"- Junior median salary: ${medians['Junior (Entry)']:,.0f}")
        print(f"- Senior median salary: ${medians['Senior']:,.0f} (+{growth:.0f}% vs Junior)")

    us_median = df[df["company_location"] == "US"]["salary_in_usd"].median()
    other_median = df[df["company_location"] != "US"]["salary_in_usd"].median()
    if not np.isnan(us_median) and not np.isnan(other_median):
        print(f"- US median salary: ${us_median:,.0f} vs ${other_median:,.0f} in other countries.")


if __name__ == "__main__":
    if not os.path.exists(DATA_PATH):
        print(f"Error: file '{DATA_PATH}' not found.")
    else:
        cleaned_df = load_and_clean_data(DATA_PATH)
        create_visualizations(cleaned_df)
        train_and_evaluate_models(cleaned_df)
        generate_storytelling_summary(cleaned_df)