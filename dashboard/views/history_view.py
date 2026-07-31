import streamlit as st
import pandas as pd

def render_history_view(db_manager):
    """Renders the SQLite Prediction History database viewer."""
    st.markdown("<h1 class='page-title'>Prediction Auditing History</h1>", unsafe_allow_html=True)
    st.markdown("<p class='page-subtitle'>Inspect the local SQLite ledger containing transaction records evaluated in real-time.</p>", unsafe_allow_html=True)
    
    # Retrieve data
    df_history = db_manager.get_prediction_history()
    
    if len(df_history) == 0:
        st.info("ℹ️ Prediction History database is currently empty. Run predictions on the 'Fraud Prediction' page first.")
        return
        
    st.markdown("### Ledger Statistics")
    
    # Stats
    total_records = len(df_history)
    flagged_fraud = len(df_history[df_history['prediction'] == 1])
    avg_score = df_history['risk_score'].mean()
    
    col1, col2, col3 = st.columns(3)
    col1.metric("History Count", f"{total_records} Records")
    col2.metric("Flagged Fraud", f"{flagged_fraud} Audits")
    col3.metric("Avg Risk Score", f"{avg_score:.2f} / 100")
    
    st.markdown("### Search and Filter Ledger")
    
    # Filters
    col_f1, col_f2, col_f3 = st.columns(3)
    with col_f1:
        search_cust = st.text_input("Search Customer ID (CUST...)").strip()
    with col_f2:
        models_list = ["All"] + df_history['model_used'].unique().tolist()
        filter_model = st.selectbox("Filter Model Used", options=models_list)
    with col_f3:
        risk_cats = ["All"] + df_history['risk_category'].unique().tolist()
        filter_risk = st.selectbox("Filter Risk Category (History)", options=risk_cats)
        
    # Apply filters
    filtered_history = df_history.copy()
    if search_cust:
        filtered_history = filtered_history[filtered_history['customer_id'].str.contains(search_cust, case=False, na=False)]
    if filter_model != "All":
        filtered_history = filtered_history[filtered_history['model_used'] == filter_model]
    if filter_risk != "All":
        filtered_history = filtered_history[filtered_history['risk_category'] == filter_risk]
        
    st.markdown(f"**Showing {len(filtered_history):,} records matching filters**")
    st.dataframe(filtered_history, use_container_width=True)
    
    # Export csv
    csv = filtered_history.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Download Active Ledger (CSV)",
        data=csv,
        file_name="sqlite_prediction_history_ledger.csv",
        mime="text/csv"
    )
    
    # Clear History Database
    st.markdown("---")
    st.markdown("### Ledger Maintenance")
    st.markdown("Permanently delete all transaction audits from the local SQLite prediction history table.")
    
    confirm_clear = st.checkbox("Confirm database truncate. This action is irreversible.")
    if st.button("🗑️ Truncate Prediction History Table", disabled=not confirm_clear, type="primary"):
        db_manager.clear_history()
        st.success("Ledger truncated successfully. Reloading view...")
        st.rerun()
