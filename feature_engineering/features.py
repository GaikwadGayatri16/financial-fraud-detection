import numpy as np
import pandas as pd
from utils.logger import setup_logger

logger = setup_logger("feature_engineering", "feature_engineering.log")

def compute_cyclical_time_features(df):
    """
    Applies cyclical encoding (sine/cosine transformations) to time dimensions
    (Hour, Day, Month) to preserve temporal continuity.
    """
    logger.info("Computing cyclical time features...")
    df_out = df.copy()
    
    # Hour cyclical encoding (24 hours)
    if 'Transaction_Hour' in df_out.columns:
        df_out['Hour_Sin'] = np.sin(2 * np.pi * df_out['Transaction_Hour'] / 24.0)
        df_out['Hour_Cos'] = np.cos(2 * np.pi * df_out['Transaction_Hour'] / 24.0)
        
    # Day cyclical encoding (average 31 days)
    if 'Transaction_Day' in df_out.columns:
        df_out['Day_Sin'] = np.sin(2 * np.pi * df_out['Transaction_Day'] / 31.0)
        df_out['Day_Cos'] = np.cos(2 * np.pi * df_out['Transaction_Day'] / 31.0)
        
    # Month cyclical encoding (12 months)
    if 'Transaction_Month' in df_out.columns:
        df_out['Month_Sin'] = np.sin(2 * np.pi * df_out['Transaction_Month'] / 12.0)
        df_out['Month_Cos'] = np.cos(2 * np.pi * df_out['Transaction_Month'] / 12.0)
        
    return df_out

def calculate_single_transaction_risk(inputs, weights=None):
    """
    Calculates detailed risk scores and category for a single transaction input.
    Used by the Streamlit prediction page to compute risk score cards.
    """
    if weights is None:
        weights = {"customer": 0.10, "location": 0.25, "device": 0.25, "merchant": 0.20, "behaviour": 0.20}
        
    # Extract values with fallbacks
    credit_score = float(inputs.get("Credit_Score", 700))
    kyc_verified = float(inputs.get("KYC_Verified", 1))
    
    ip_risk = float(inputs.get("IP_Risk_Score", 15))
    distance = float(inputs.get("Distance_From_Home", 10))
    time_since_last = float(inputs.get("Time_Since_Last_Transaction", 120))
    geo_velocity = distance / (time_since_last / 60.0 + 1e-5) # speed in km/hr
    high_risk_country = float(inputs.get("High_Risk_Country", 0))
    
    device_trust = float(inputs.get("Device_Trust_Score", 85))
    rooted = float(inputs.get("Rooted_Device", 0))
    vpn = float(inputs.get("VPN_Used", 0))
    proxy = float(inputs.get("Proxy_Used", 0))
    
    merchant_reputation = float(inputs.get("Merchant_Reputation", 90))
    merchant_fraud_history = float(inputs.get("Merchant_Fraud_History", 0))
    
    amount = float(inputs.get("Transaction_Amount", 100))
    avg_spend = float(inputs.get("Average_Spend", 100))
    amount_deviation = amount / (avg_spend + 1e-5)
    velocity = float(inputs.get("Transaction_Velocity", 1))
    hour = int(inputs.get("Transaction_Hour", 12))
    suspicious_keyword = 1.0 if inputs.get("Suspicious_Keyword", "No") == "Yes" else 0.0
    
    # 1. Location Risk
    loc_score = ip_risk * 0.5 + min(20.0, distance / 5000.0 * 20.0) + min(20.0, geo_velocity / 100.0 * 20.0) + high_risk_country * 10.0
    loc_score = max(0.0, min(100.0, loc_score))
    
    # 2. Device Risk
    dev_score = 100 - device_trust + rooted * 20.0 + vpn * 15.0 + proxy * 15.0
    dev_score = max(0.0, min(100.0, dev_score))
    
    # 3. Merchant Risk
    merch_score = 100 - merchant_reputation + merchant_fraud_history * 30.0
    merch_score = max(0.0, min(100.0, merch_score))
    
    # 4. Behaviour Risk
    peak_hour = 1.0 if (hour >= 23 or hour <= 4) else 0.0
    beh_score = min(40.0, amount_deviation * 10.0) + min(30.0, velocity * 3.0) + peak_hour * 15.0 + suspicious_keyword * 15.0
    beh_score = max(0.0, min(100.0, beh_score))
    
    # 5. Customer Risk
    cust_risk = (850.0 - credit_score) / 350.0 * 60.0 + (1.0 - kyc_verified) * 40.0
    cust_risk = max(0.0, min(100.0, cust_risk))
    
    # Overall Risk
    overall_score = (
        weights.get("customer", 0.1) * cust_risk +
        weights.get("location", 0.25) * loc_score +
        weights.get("device", 0.25) * dev_score +
        weights.get("merchant", 0.2) * merch_score +
        weights.get("behaviour", 0.2) * beh_score
    )
    overall_score = max(0.0, min(100.0, overall_score))
    
    # Categories
    if overall_score < 30:
        category = "Low"
        action = "Approve"
    elif overall_score < 60:
        category = "Medium"
        action = "Review"
    elif overall_score < 85:
        category = "High"
        action = "Review"
    else:
        category = "Critical"
        action = "Block"
        
    return {
        "Customer_Risk": round(cust_risk, 2),
        "Location_Risk_Score": round(loc_score, 2),
        "Device_Risk_Score": round(dev_score, 2),
        "Merchant_Risk_Score": round(merch_score, 2),
        "Behaviour_Risk_Score": round(beh_score, 2),
        "Overall_Risk_Score": round(overall_score, 2),
        "Risk_Category": category,
        "Recommended_Action": action
    }
