import streamlit as st
import os
import pandas as pd
import yaml

def render_settings_view():
    """Renders the settings configuration view."""
    st.markdown("<h1 class='page-title'>System Configuration & Settings</h1>", unsafe_allow_html=True)
    st.markdown("<p class='page-subtitle'>Manage operational parameters, switch active models, adjust classification thresholds, and recalibrate risk scores.</p>", unsafe_allow_html=True)
    
    saved_models_dir = "saved_models"
    leaderboard_path = os.path.join(saved_models_dir, "leaderboard.csv")
    
    # 1. Model Selection
    st.markdown("### Active Machine Learning Model")
    if os.path.exists(leaderboard_path):
        lb_df = pd.read_csv(leaderboard_path)
        trained_models = lb_df["Model_Name"].tolist()
        
        # Load metadata to get default active model
        active_model_default = trained_models[0]
        meta_path = os.path.join(saved_models_dir, "best_model_metadata.yaml")
        if os.path.exists(meta_path):
            try:
                with open(meta_path, "r") as f:
                    meta = yaml.safe_load(f)
                    active_model_default = meta.get("best_model_name", active_model_default)
            except Exception:
                pass
                
        # Initialize session state for active model
        if "active_model" not in st.session_state:
            st.session_state.active_model = active_model_default
            
        selected_model = st.selectbox(
            "Select Active Inference Model",
            options=trained_models,
            index=trained_models.index(st.session_state.active_model) if st.session_state.active_model in trained_models else 0,
            help="Select which machine learning model weights to use for predictions."
        )
        
        if selected_model != st.session_state.active_model:
            st.session_state.active_model = selected_model
            # Overwrite best_model.pkl link or copy weights to best_model.pkl
            import shutil
            model_file = f"model_{selected_model.replace(' ', '_').lower()}.pkl"
            try:
                shutil.copy(
                    os.path.join(saved_models_dir, model_file),
                    os.path.join(saved_models_dir, "best_model.pkl")
                )
                st.toast(f"Swapped inference engine to: {selected_model}")
            except Exception as e:
                st.error(f"Could not swap active model weights file: {str(e)}")
    else:
        st.info("ℹ️ No trained models registry found. Defaulting to system baselines. Train models first.")
        
    # 2. Threshold slider
    st.markdown("### Decision Classification Threshold")
    if "decision_threshold" not in st.session_state:
        st.session_state.decision_threshold = 0.5
        
    threshold = st.slider(
        "Fraud Classification Threshold (Probability)",
        min_value=0.0, max_value=1.0,
        value=st.session_state.decision_threshold,
        step=0.05,
        help="Transactions with a predicted probability above this threshold are classified as Fraudulent."
    )
    if threshold != st.session_state.decision_threshold:
        st.session_state.decision_threshold = threshold
        st.toast(f"Classification threshold set to: {threshold}")
        
    # 3. Risk Weights Settings
    st.markdown("### Risk Analytics Weight Recalibration")
    st.markdown("Adjust how individual telemetry risk metrics are weighted when calculating the **Overall Risk Score (0-100)**.")
    
    # Defaults
    w_cust = st.number_input("Customer Profile Weight", min_value=0.0, max_value=1.0, value=0.10, step=0.05)
    w_loc = st.number_input("Geographic/Location Weight", min_value=0.0, max_value=1.0, value=0.25, step=0.05)
    w_dev = st.number_input("Device Telemetry Weight", min_value=0.0, max_value=1.0, value=0.25, step=0.05)
    w_merch = st.number_input("Merchant Reputation Weight", min_value=0.0, max_value=1.0, value=0.20, step=0.05)
    w_beh = st.number_input("Behaviour/Velocity Weight", min_value=0.0, max_value=1.0, value=0.20, step=0.05)
    
    total_w = w_cust + w_loc + w_dev + w_merch + w_beh
    if abs(total_w - 1.0) > 1e-5:
        st.warning(f"⚠️ Weights sum to **{total_w:.2f}**. They MUST sum to exactly **1.00** for proper risk index calibration.")
    else:
        st.success("✅ Risk weights sum to exactly 1.00. Configuration calibrated.")
        if "risk_weights" not in st.session_state or st.session_state.risk_weights != {"customer": w_cust, "location": w_loc, "device": w_dev, "merchant": w_merch, "behaviour": w_beh}:
            st.session_state.risk_weights = {
                "customer": w_cust,
                "location": w_loc,
                "device": w_dev,
                "merchant": w_merch,
                "behaviour": w_beh
            }
            st.toast("Weights updated.")
