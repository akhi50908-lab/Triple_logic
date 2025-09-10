import os
import pandas as pd
import requests

# ----------------------
# CSV Parsing Utilities
# ----------------------
def parse_transactions(csv_file):
    """Load and clean a CSV file of transactions."""
    df = pd.read_csv(csv_file)
    # Ensure standard columns
    expected_cols = {"date", "amount", "category", "description"}
    if not expected_cols.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: {expected_cols}")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "amount"])
    return df


def summarize_budget(df):
    """Summarize spending by category and total."""
    summary = df.groupby("category")["amount"].sum().reset_index()
    total_spent = df["amount"].sum()
    return summary, total_spent


def generate_insights(df):
    """Return simple insights like top spending category."""
    if df.empty:
        return "No transactions to analyze."
    summary, total_spent = summarize_budget(df)
    top_cat = summary.loc[summary["amount"].idxmax()]
    return (
        f"You spent a total of {total_spent:.2f}. "
        f"Your highest spending was in {top_cat['category']} with {top_cat['amount']:.2f}."
    )


# ----------------------
# Hugging Face Granite Integration
# ----------------------
HF_API_TOKEN = os.getenv("HF_API_TOKEN")
HF_MODEL = os.getenv("HF_MODEL",