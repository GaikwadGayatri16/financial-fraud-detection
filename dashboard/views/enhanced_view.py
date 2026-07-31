import streamlit as st
import pandas as pd
import plotly.express as px

def render_enhanced_view(df):
    """Renders the Enhanced Dataset Explorer view."""
    st.markdown("<h1 class='page-title'>Enhanced Enterprise Dataset Explorer</h1>", unsafe_allow_html=True)
    st.markdown("<p class='page-subtitle'>Inspect the enriched corporate banking dataset generated via statistical simulations.</p>", unsafe_allow_html=True)
    
    # Dataset statistics
    st.info(f"The original 14-column dataset has been expanded to a realistic **{df.shape[1]}-column banking dataset** (5000 rows) including customer demographics, payment profiles, location telemetry, device trust parameters, security actions, and derived risk weights.")
    
    # Select feature groups to inspect
    group_options = ["Customer Demographics", "Device Telemetry", "Geographical Details", "Merchant Profiles", "Payment Details", "Security Indicators", "Derived Business Features"]
    selected_group = st.selectbox("Select Attribute Group to Inspect", options=group_options)
    
    # Map groups to column lists
    column_mappings = {
        "Customer Demographics": ["Customer_ID", "Customer_Age", "Gender", "Occupation", "Annual_Income", "Employment_Status", "Customer_Segment", "Account_Age_Days", "Credit_Score", "Credit_Limit", "Customer_Risk_Profile", "KYC_Verified", "Loyalty_Level"],
        "Device Telemetry": ["Device_Type", "Operating_System", "Browser", "Device_Age", "Device_Trust_Score", "Device_Registration_Days", "Device_Change_Frequency", "Rooted_Device", "VPN_Used", "Proxy_Used", "Public_Wifi"],
        "Geographical Details": ["Country", "State", "City", "Latitude", "Longitude", "Transaction_Country", "Distance_From_Home", "Geo_Velocity", "Location_Change_Count", "High_Risk_Country", "IP_Risk_Score"],
        "Merchant Profiles": ["Merchant_ID", "Merchant_Name", "Merchant_Category", "Merchant_Age", "Merchant_Country", "Merchant_Risk_Level", "Merchant_Reputation", "Merchant_Fraud_History", "Merchant_Frequency"],
        "Payment Details": ["Payment_Method", "Card_Type", "Card_Present", "Contactless", "Online_Transaction", "POS_Transaction", "ATM_Transaction", "International_Transaction", "EMI_Flag", "Recurring_Payment", "Cashback_Flag"],
        "Security Indicators": ["OTP_Verified", "Biometric_Authentication", "Failed_Login_Attempts", "Password_Reset_24H", "MFA_Enabled", "Suspicious_Login", "Authentication_Score"],
        "Derived Business Features": ["Customer_Lifetime_Value", "Average_Weekly_Spend", "Average_Monthly_Spend", "Merchant_Visit_Frequency", "Device_Usage_Frequency", "Customer_Behaviour_Score", "Merchant_Risk_Score", "Device_Risk_Score", "Location_Risk_Score", "Behaviour_Risk_Score", "Overall_Risk_Score", "Risk_Category", "Fraud_Probability", "Fraud_Score"]
    }
    
    cols_to_show = column_mappings[selected_group]
    # Add target fraudulent label for context
    if "Fraudulent" not in cols_to_show:
        cols_to_show.append("Fraudulent")
        
    st.markdown(f"### {selected_group} Attributes (Subset View)")
    st.dataframe(df[cols_to_show].head(100), use_container_width=True)
    
    # Download
    csv = df[cols_to_show].to_csv(index=False).encode('utf-8')
    st.download_button(
        label=f"Download {selected_group} Subset (CSV)",
        data=csv,
        file_name=f"enhanced_dataset_{selected_group.lower().replace(' ', '_')}.csv",
        mime="text/csv"
    )
    
    # Analytical correlation segment
    st.markdown("### Feature Enriched Fraud Signatures")
    st.markdown("Compare the distribution of simulated variables between fraudulent and normal transactions:")
    
    if selected_group == "Customer Demographics":
        # Age or Annual Income comparison
        fig = px.box(df, x='Fraudulent', y='Credit_Score', points="all", color='Fraudulent',
                     title="Credit Score by Fraud Status", color_discrete_sequence=['#10b981', '#ef4444'])
        st.plotly_chart(fig, use_container_width=True)
        
    elif selected_group == "Device Telemetry":
        # VPN or Device Trust score comparison
        fig = px.histogram(df, x='Device_Trust_Score', color='Fraudulent', barmode='overlay',
                           title="Device Trust Score Distribution (Overlay)", color_discrete_sequence=['#10b981', '#ef4444'])
        st.plotly_chart(fig, use_container_width=True)
        
    elif selected_group == "Geographical Details":
        # Distance from home comparison
        fig = px.box(df, x='Fraudulent', y='Distance_From_Home', color='Fraudulent', log_y=True,
                     title="Distance From Home (Log Scale) by Fraud Status", color_discrete_sequence=['#10b981', '#ef4444'])
        st.plotly_chart(fig, use_container_width=True)
        
    elif selected_group == "Merchant Profiles":
        # Merchant reputation comparison
        fig = px.box(df, x='Fraudulent', y='Merchant_Reputation', color='Fraudulent',
                     title="Merchant Reputation by Fraud Status", color_discrete_sequence=['#10b981', '#ef4444'])
        st.plotly_chart(fig, use_container_width=True)
        
    elif selected_group == "Payment Details":
        # Count of payment channel types
        pm_df = df.groupby(['Payment_Method', 'Fraudulent']).size().reset_index(name='Count')
        fig = px.bar(pm_df, x='Payment_Method', y='Count', color='Fraudulent', barmode='group',
                     title="Payment Method Volume by Fraud Status", color_discrete_sequence=['#10b981', '#ef4444'])
        st.plotly_chart(fig, use_container_width=True)
        
    elif selected_group == "Security Indicators":
        # Authentication score comparison
        fig = px.box(df, x='Fraudulent', y='Authentication_Score', color='Fraudulent',
                     title="Authentication Score by Fraud Status", color_discrete_sequence=['#10b981', '#ef4444'])
        st.plotly_chart(fig, use_container_width=True)
        
    elif selected_group == "Derived Business Features":
        # Overall risk score comparison
        fig = px.violin(df, x='Fraudulent', y='Overall_Risk_Score', color='Fraudulent', box=True, points="all",
                        title="Derived Overall Risk Score Distribution", color_discrete_sequence=['#10b981', '#ef4444'])
        st.plotly_chart(fig, use_container_width=True)
