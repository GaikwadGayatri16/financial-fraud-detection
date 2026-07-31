import streamlit as st
import pandas as pd

def render_explorer(raw_df):
    """Renders the Dataset Explorer view for the raw dataset."""
    st.markdown("<h1 class='page-title'>Raw Dataset Explorer</h1>", unsafe_allow_html=True)
    st.markdown("<p class='page-subtitle'>Inspect, query, and filter the original base banking transactions dataset.</p>", unsafe_allow_html=True)
    
    # Dataset Summary Metrics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Records", f"{len(raw_df):,}")
    with col2:
        st.metric("Data Dimensions", f"{raw_df.shape[0]} Rows × {raw_df.shape[1]} Columns")
    with col3:
        if 'Fraudulent' in raw_df.columns:
            fraud_count = raw_df['Fraudulent'].sum()
            st.metric("Fraud Records (Raw)", f"{fraud_count:,}", f"{(fraud_count/len(raw_df)*100):.2f}% Alert Rate")
            
    st.markdown("### Interactive Filters")
    # Filters in columns
    f1, f2, f3 = st.columns(3)
    with f1:
        selected_cities = st.multiselect("Select City/Location", options=raw_df['Location'].unique().tolist())
    with f2:
        selected_payments = st.multiselect("Select Payment Method", options=raw_df['Payment_Method'].unique().tolist())
    with f3:
        if 'Fraudulent' in raw_df.columns:
            fraud_options = ["All", "Fraud Only", "Legitimate Only"]
            selected_fraud = st.selectbox("Filter Fraud Status", options=fraud_options)
            
    # Filter slider
    min_amount = float(raw_df['Transaction_Amount'].min())
    max_amount = float(raw_df['Transaction_Amount'].max())
    amount_range = st.slider("Transaction Amount Range (INR)", min_value=min_amount, max_value=max_amount, value=(min_amount, max_amount))
    
    # Apply filters
    filtered_df = raw_df.copy()
    if selected_cities:
        filtered_df = filtered_df[filtered_df['Location'].isin(selected_cities)]
    if selected_payments:
        filtered_df = filtered_df[filtered_df['Payment_Method'].isin(selected_payments)]
    if 'Fraudulent' in raw_df.columns:
        if selected_fraud == "Fraud Only":
            filtered_df = filtered_df[filtered_df['Fraudulent'] == 1]
        elif selected_fraud == "Legitimate Only":
            filtered_df = filtered_df[filtered_df['Fraudulent'] == 0]
            
    filtered_df = filtered_df[
        (filtered_df['Transaction_Amount'] >= amount_range[0]) & 
        (filtered_df['Transaction_Amount'] <= amount_range[1])
    ]
    
    st.markdown(f"**Found {len(filtered_df):,} matching transactions**")
    st.dataframe(filtered_df.head(200), use_container_width=True)
    
    # Download button
    csv = filtered_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Download Filtered Data (CSV)",
        data=csv,
        file_name="filtered_raw_transactions.csv",
        mime="text/csv"
    )
    
    # Data Dictionary
    with st.expander("Show Data Dictionary (Raw Columns)"):
        dictionary = {
            "Transaction_ID": "Unique identifier representing a single financial transfer or payment.",
            "Customer_ID": "Unique identification code assigned to the banking client.",
            "Transaction_Date": "Timestamp indicating when the transaction occurred.",
            "Transaction_Amount": "The total monetary value of the transaction in INR.",
            "Merchant_Category": "Retail classification of the transaction receiver (e.g. Travel, Electronics).",
            "Payment_Method": "Mechanism used to settle the payment (Credit Card, PayPal, UPI, etc.).",
            "Device_Type": "Terminal or hardware interface utilized (POS, Mobile, Desktop).",
            "Location": "Geographic city where the transaction was requested.",
            "Is_International": "Flag (0 or 1) indicating if transaction occurred outside the customer's home country.",
            "Previous_Transactions": "Historical count of client transactions in the audit period.",
            "Average_Spend": "Historical average transaction value of the customer.",
            "Account_Age_Days": "Duration of the customer's banking relationship in days.",
            "Suspicious_Keyword": "Whether a known risky indicator was detected in the transaction comments (Yes/No).",
            "Fraudulent": "Target label (1 for verified fraud, 0 for normal)."
        }
        for col, desc in dictionary.items():
            st.markdown(f"- **{col}**: {desc}")
