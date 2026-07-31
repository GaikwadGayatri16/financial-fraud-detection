import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt
from feature_engineering.features import calculate_single_transaction_risk
from preprocessing.data_preprocessing import DataPreprocessor
from models.model_wrapper import load_model
from explainability.shap_explainers import SHAPExplainerManager

def render_prediction_view(db_manager):
    """Renders the Real-Time Prediction page."""
    st.markdown("<h1 class='page-title'>Real-Time Transaction Audit</h1>", unsafe_allow_html=True)
    st.markdown("<p class='page-subtitle'>Manually execute real-time transaction evaluations and record decision actions in the audit ledger.</p>", unsafe_allow_html=True)
    
    saved_models_dir = "saved_models"
    best_model_path = os.path.join(saved_models_dir, "best_model.pkl")
    preprocessor_path = os.path.join(saved_models_dir, "preprocessor.pkl")
    
    if not (os.path.exists(best_model_path) and os.path.exists(preprocessor_path)):
        st.warning("⚠️ Active ML model or data preprocessor not found. Please navigate to the 'Model Training' page and execute training first.")
        return
        
    st.markdown("### Transaction Telemetry Entry Form")
    
    # 3-column input form
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("Client Details")
        cust_id = st.text_input("Customer ID", value="CUST9999")
        cust_age = st.slider("Customer Age", min_value=18, max_value=85, value=35)
        gender = st.selectbox("Gender", options=["Male", "Female", "Other"])
        occupation = st.selectbox("Occupation", options=["Engineer", "Doctor", "Teacher", "Student", "Self-Employed", "Manager", "Retired", "Sales", "Unemployed"])
        annual_income = st.number_input("Annual Income (INR)", min_value=12000, value=85000)
        credit_score = st.slider("Credit Score", min_value=300, max_value=850, value=710)
        kyc = st.checkbox("KYC Verified", value=True)
        
    with col2:
        st.subheader("Transaction Metadata")
        txn_id = st.text_input("Transaction ID", value=f"T{np.random.randint(100000, 999999)}")
        amount = st.number_input("Amount (INR)", min_value=1.0, value=1500.0)
        average_spend = st.number_input("Average Spend (INR)", min_value=1.0, value=1000.0)
        merchant_cat = st.selectbox("Merchant Category", options=['Travel', 'Utilities', 'Entertainment', 'Health', 'Fashion', 'Grocery', 'Food', 'Electronics'])
        payment_method = st.selectbox("Payment Method", options=['PayPal', 'Debit Card', 'NetBanking', 'Credit Card', 'UPI'])
        device_type = st.selectbox("Device Type", options=['Mobile', 'Desktop', 'POS'])
        location = st.selectbox("City/Location", options=['Bengaluru', 'Kolkata', 'Mumbai', 'Delhi', 'Chennai', 'Pune', 'Hyderabad'])
        is_international = st.checkbox("International Transaction", value=False)
        
    with col3:
        st.subheader("Device & Network Telemetry")
        device_trust = st.slider("Device Trust Score", min_value=0, max_value=100, value=85)
        failed_logins = st.slider("Failed Login Attempts", min_value=0, max_value=5, value=0)
        vpn = st.checkbox("VPN Connection Detected")
        proxy = st.checkbox("Proxy Server Detected")
        public_wifi = st.checkbox("Public Wi-Fi Connection")
        rooted = st.checkbox("Rooted/Jailbroken Device")
        suspicious_keyword = st.selectbox("Suspicious Keyword in Comments", options=["No", "Yes"])
        
    # Submit button
    if st.button("🔍 Audit Transaction", use_container_width=True):
        inputs = {
            "Customer_ID": cust_id,
            "Customer_Age": cust_age,
            "Gender": gender,
            "Occupation": occupation,
            "Annual_Income": annual_income,
            "Credit_Score": credit_score,
            "KYC_Verified": 1 if kyc else 0,
            
            "Transaction_ID": txn_id,
            "Transaction_Amount": amount,
            "Average_Spend": average_spend,
            "Merchant_Category": merchant_cat,
            "Payment_Method": payment_method,
            "Device_Type": device_type,
            "Location": location,
            "Is_International": 1 if is_international else 0,
            
            "Device_Trust_Score": device_trust,
            "Failed_Login_Attempts": failed_logins,
            "VPN_Used": 1 if vpn else 0,
            "Proxy_Used": 1 if proxy else 0,
            "Public_Wifi": 1 if public_wifi else 0,
            "Rooted_Device": 1 if rooted else 0,
            "Suspicious_Keyword": suspicious_keyword,
            
            # Map standard features
            "Employment_Status": "Employed" if occupation not in ["Student", "Retired", "Unemployed"] else ("Retired" if occupation == "Retired" else "Unemployed"),
            "Customer_Segment": "VIP" if annual_income > 150000 else ("Premium" if annual_income > 80000 else "Standard"),
            "Loyalty_Level": "Gold",
            "Distance_From_Home": 2500.0 if is_international else 15.0,
            "Time_Since_Last_Transaction": 30.0,
            "Transaction_Velocity": 2,
            "IP_Risk_Score": 85 if vpn or proxy else 15,
            "High_Risk_Country": 1 if is_international and np.random.choice([True, False]) else 0,
            "Merchant_Reputation": 40 if is_international else 85,
            "Merchant_Fraud_History": 1 if is_international and np.random.choice([True, False]) else 0,
        }
        
        # Calculate derived business features using formulas
        risk_profile = calculate_single_transaction_risk(inputs)
        
        # Format values for preprocessor pipeline input
        full_inputs = inputs.copy()
        full_inputs["State"] = "Karnataka" # default
        full_inputs["Card_Type"] = "Visa" if "Card" in payment_method else "None"
        full_inputs["Merchant_Risk_Level"] = "Critical" if is_international else "Low"
        
        # Create a single-row dataframe for processing
        input_df = pd.DataFrame([full_inputs])
        
        with st.spinner("Executing model predictions..."):
            try:
                # Load preprocessor and model
                preprocessor = DataPreprocessor.load(preprocessor_path)
                model = load_model(best_model_path)
                
                # Transform single row
                input_processed = preprocessor.transform(input_df)
                # Drop target if added by preprocessor by accident
                if "Fraudulent" in input_processed.columns:
                    input_processed = input_processed.drop(columns=["Fraudulent"])
                    
                # Predict probability
                if hasattr(model, "predict_proba"):
                    prob = model.predict_proba(input_processed)[0, 1]
                else:
                    if hasattr(model, "decision_function"):
                        score = model.decision_function(input_processed)[0]
                        prob = 1.0 / (1.0 + np.exp(-score))
                    else:
                        prob = float(model.predict(input_processed)[0])
                        
                prediction_class = 1 if prob >= 0.5 else 0
                
            except Exception as e:
                st.error(f"Prediction Pipeline Error: {str(e)}")
                return
                
        # Display Results
        st.markdown("---")
        st.markdown("### Evaluation Results")
        
        res_col1, res_col2 = st.columns([1, 2])
        
        with res_col1:
            st.markdown("#### Risk & Action Assessment")
            
            risk_score = risk_profile["Overall_Risk_Score"]
            risk_cat = risk_profile["Risk_Category"]
            recommended_action = risk_profile["Recommended_Action"]
            
            # Map action to alert styling
            if recommended_action == "Block":
                st.markdown(f"""
                    <div class='alert-banner'>
                        <h3>🔴 ACTION: BLOCK TRANSACTION</h3>
                        <p>Fraud Class: <b>Flagged (Fraud)</b></p>
                        <p>Fraud Probability: <b>{prob:.2%}</b></p>
                        <p>Platform Risk Score: <b>{risk_score:.1f} / 100</b></p>
                        <p>Severity Category: <b>{risk_cat} Risk</b></p>
                    </div>
                """, unsafe_allow_html=True)
            elif recommended_action == "Review":
                st.markdown(f"""
                    <div class='alert-banner kpi-warning' style='background-color:rgba(245,158,11,0.1);color:#fef08a;'>
                        <h3>🟡 ACTION: FLAG FOR MANUAL REVIEW</h3>
                        <p>Fraud Class: <b>Suspicious</b></p>
                        <p>Fraud Probability: <b>{prob:.2%}</b></p>
                        <p>Platform Risk Score: <b>{risk_score:.1f} / 100</b></p>
                        <p>Severity Category: <b>{risk_cat} Risk</b></p>
                    </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                    <div class='alert-banner alert-success'>
                        <h3>🟢 ACTION: APPROVE TRANSACTION</h3>
                        <p>Fraud Class: <b>Verified Safe (Legit)</b></p>
                        <p>Fraud Probability: <b>{prob:.2%}</b></p>
                        <p>Platform Risk Score: <b>{risk_score:.1f} / 100</b></p>
                        <p>Severity Category: <b>{risk_cat} Risk</b></p>
                    </div>
                """, unsafe_allow_html=True)
                
            # Log prediction to SQLite
            db_manager.insert_prediction(
                transaction_id=txn_id,
                customer_id=cust_id,
                amount=amount,
                merchant_category=merchant_cat,
                payment_method=payment_method,
                device_type=device_type,
                location=location,
                risk_score=risk_score,
                fraud_probability=prob,
                prediction=prediction_class,
                risk_category=risk_cat,
                recommended_action=recommended_action,
                model_used=model.__class__.__name__
            )
            st.info("💾 Record successfully synchronized with the prediction history database.")
            
        with res_col2:
            st.markdown("#### Local Explainability (XAI Waterfall)")
            try:
                # Load explainer sample
                X_test = joblib.load(os.path.join(saved_models_dir, "X_test.pkl"))
                shap_manager = SHAPExplainerManager(model, X_test.head(20))
                
                fig_water = shap_manager.get_local_waterfall_plot(input_processed, prob)
                if fig_water is not None:
                    st.pyplot(fig_water)
                    plt.close(fig_water)
                else:
                    st.error("SHAP values could not be visualised for this model class.")
            except Exception as ex:
                st.error(f"SHAP Explainer Error: {str(ex)}")
