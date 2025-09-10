"""
chatboot.py

Streamlit frontend for the Personal Finance Chatbot.
Depends on finance_tools.py for summarization, insights, and model calls.

Run with:  streamlit run chatboot.py
"""

import streamlit as st
import pandas as pd
import os

from finance_tools import (
    read_transactions_csv,
    summarize_transactions,
    spending_insights,
    build_granite_prompt,
    call_hf_inference,
)

# ------------------------- Streamlit UI -------------------------
st.set_page_config(page_title="Personal Finance Chatbot", page_icon="💰", layout="wide")
st.title("💰 Personal Finance Chatbot")

# Sidebar: Profile
st.sidebar.header("User Profile")
name = st.sidebar.text_input("Name", "Akhila")
age = st.sidebar.text_input("Age", "23")
demographic = st.sidebar.selectbox("Demographic", ["student", "professional"])
income = st.sidebar.number_input("Monthly Income (₹)", min_value=0, step=1000)

profile = {"name": name, "age": age, "income": str(income)}

# Sidebar: Upload transactions
st.sidebar.header("Transactions")
uploaded = st.sidebar.file_uploader("Upload CSV of transactions", type=["csv"])
summary = None
if uploaded:
    try:
        df = read_transactions_csv(uploaded)
        summary = summarize_transactions(df)
        st.sidebar.success(f"Loaded {summary['rows']} transactions.")
    except Exception as e:
        st.sidebar.error(f"Failed to read CSV: {e}")

# Chat section
st.subheader("Chat with your finance assistant")
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

user_input = st.text_input("Ask me anything about your finances:")
if st.button("Send") and user_input:
    # build prompt
    prompt = build_granite_prompt(user_input, profile=profile, demographic=demographic)

    # append summary info if available
    if summary:
        prompt += "\n\nHere is a summary of the user's transactions:" + str(summary)

    # call model
    answer = call_hf_inference(prompt)

    st.session_state.chat_history.append(("user", user_input))
    st.session_state.chat_history.append(("bot", answer))

# Display chat history
for role, msg in st.session_state.chat_history:
    if role == "user":
        st.markdown(f"**You:** {msg}")
    else:
        st.markdown(f"**Bot:** {msg}")

# If summary exists, show quick insights
if summary:
    st.subheader("📊 Spending Insights")
    insights = spending_insights(summary, income=income if income > 0 else None)
    st.write("### Insights")
    for i in insights["insights"]:
        st.markdown(f"- {i}")
    st.write("### Suggestions")
    for s in insights["suggestions"]:
        st.markdown(f"- {s}")
