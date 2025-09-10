import streamlit as st
import pandas as pd
from utils import load_csv, clean_transactions, summarize_spending, build_prompt, format_response
from finance_tools import query_hf_model

# ----------------------
# Streamlit App Layout
# ----------------------
st.set_page_config(page_title="Personal Finance Chatbot", layout="wide")
st.title("💰 Personal Finance Chatbot")

# Sidebar user profile
st.sidebar.header("User Profile")
user_profile = {
    "name": st.sidebar.text_input("Name", "Akhila"),
    "age": st.sidebar.number_input("Age", 21, 100, 25),
    "demographic": st.sidebar.selectbox("Demographic", ["student", "professional", "general"]),
    "income": st.sidebar.number_input("Monthly Income", 0, 1000000, 50000)
}

# File upload
uploaded_file = st.file_uploader("Upload your transactions (CSV)", type=["csv"])
transactions_df = None

if uploaded_file is not None:
    try:
        transactions_df = load_csv(uploaded_file)
        transactions_df = clean_transactions(transactions_df)
        st.subheader("📊 Transactions Preview")
        st.dataframe(transactions_df.head())

        # Spending summary
        try:
            summary_df = summarize_spending(transactions_df)
            st.subheader("📌 Spending by Category")
            st.dataframe(summary_df)

            # Optional chart
            st.bar_chart(summary_df.set_index("category"))
        except Exception as e:
            st.warning(f"Could not summarize spending: {e}")
    except Exception as e:
        st.error(f"Error processing file: {e}")

# Chat section
st.subheader("💬 Chat with your Finance Assistant")
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

user_message = st.text_input("Type your question:")
if st.button("Send") and user_message:
    # Build prompt
    prompt = build_prompt(user_profile, user_message)

    # Query Hugging Face Granite model
    try:
        response_text = query_hf_model(prompt)
        response_text = format_response(response_text)
    except Exception as e:
        response_text = f"Error fetching response: {e}"

    # Save history
    st.session_state.chat_history.append((user_message, response_text))

# Display chat history
for user_msg, bot_reply in st.session_state.chat_history:
    st.markdown(f"**You:** {user_msg}")
    st.markdown(f"**Bot:** {bot_reply}")
