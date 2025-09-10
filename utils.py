import os
import json
import pandas as pd

# ----------------------
# File Handling Utilities
# ----------------------
def load_csv(file_path: str) -> pd.DataFrame:
    """Load a CSV file safely into a Pandas DataFrame."""
    try:
        df = pd.read_csv(file_path)
        return df
    except Exception as e:
        raise ValueError(f"Error loading CSV: {e}")


def save_json(data: dict, file_path: str):
    """Save dictionary data as JSON."""
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)


def load_json(file_path: str) -> dict:
    """Load JSON data into a Python dictionary."""
    if not os.path.exists(file_path):
        return {}
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


# ----------------------
# Data Processing Helpers
# ----------------------
def clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize transaction data (ensure correct column names & drop NaNs)."""
    df = df.rename(columns={col: col.strip().lower() for col in df.columns})
    df = df.dropna()
    return df


def summarize_spending(df: pd.DataFrame, category_col: str = "category", amount_col: str = "amount") -> pd.DataFrame:
    """Summarize spending by category."""
    if category_col not in df.columns or amount_col not in df.columns:
        raise ValueError(f"DataFrame must contain '{category_col}' and '{amount_col}' columns")
    return df.groupby(category_col)[amount_col].sum().reset_index().sort_values(by=amount_col, ascending=False)


# ----------------------
# Prompt & Chat Helpers
# ----------------------
def build_prompt(user_profile: dict, user_message: str) -> str:
    """Constructs a prompt for the AI model using user profile and message."""
    name = user_profile.get("name", "User")
    demographic = user_profile.get("demographic", "general")
    return (
        f"You are a helpful personal finance assistant.\n"
        f"User: {name} (Demographic: {demographic})\n"
        f"Message: {user_message}\n"
        f"Provide a clear, practical response in a friendly tone."
    )


def format_response(response_text: str) -> str:
    """Cleans and formats model responses."""
    return response_text.strip().replace("\n", " ")
