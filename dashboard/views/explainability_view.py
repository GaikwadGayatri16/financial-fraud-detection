import streamlit as st
import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from explainability.shap_explainers import SHAPExplainerManager
from models.model_wrapper import load_model

def render_explainability_view():
    """Renders the Explainable AI (SHAP) view."""
    st.markdown("<h1 class='page-title'>Explainable AI (XAI) Dashboard</h1>", unsafe_allow_html=True)
    st.markdown("<p class='page-subtitle'>Inspect the underlying reasons, mathematical weights, and model logic behind every transaction prediction.</p>", unsafe_allow_html=True)
    
    saved_models_dir = "saved_models"
    X_test_path = os.path.join(saved_models_dir, "X_test.pkl")
    y_test_path = os.path.join(saved_models_dir, "y_test.pkl")
    best_model_path = os.path.join(saved_models_dir, "best_model.pkl")
    
    if not (os.path.exists(X_test_path) and os.path.exists(y_test_path) and os.path.exists(best_model_path)):
        st.warning("⚠️ ML Model and Test Data splits not found. Please execute model training first.")
        return
        
    # Load dataset splits and model
    X_test = joblib.load(X_test_path)
    y_test = joblib.load(y_test_path)
    
    with st.spinner("Initializing SHAP Explainer pipeline..."):
        try:
            model = load_model(best_model_path)
            # Use a subset of 50 samples for background references and explainer responsiveness
            X_sample = X_test.head(50)
            shap_manager = SHAPExplainerManager(model, X_sample)
        except Exception as e:
            st.error(f"Error loading explainer: {str(e)}")
            return
            
    # Page Tabs
    tab1, tab2 = st.tabs(["Local Prediction Explainer", "Global Model Interpretability"])
    
    with tab1:
        st.markdown("### Explain a Single Transaction Decision")
        st.markdown("Select a transaction from the test set to trace how specific telemetry indicators contributed to the fraud probability.")
        
        # Let user select by index
        row_idx = st.slider("Select Transaction Row Index", min_value=0, max_value=len(X_test)-1, value=0)
        
        single_row = X_test.iloc[[row_idx]]
        actual_label = y_test.iloc[row_idx]
        
        # Get probability
        y_prob = 0.0
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(single_row)[0, 1]
        else:
            if hasattr(model, "decision_function"):
                score = model.decision_function(single_row)[0]
                y_prob = 1.0 / (1.0 + np.exp(-score))
            else:
                y_prob = float(model.predict(single_row)[0])
                
        # Risk score calculation
        pred_label = 1 if y_prob >= 0.5 else 0
        risk_score_display = y_prob * 100
        
        col1, col2 = st.columns([1, 2])
        with col1:
            st.markdown("#### Operational Summary")
            
            # Risk card
            if pred_label == 1:
                st.markdown(f"""
                    <div class='alert-banner'>
                        <h4>⚠️ ALERT: FLAGGED FRAUD</h4>
                        <p>Fraud Probability: <b>{y_prob:.2%}</b></p>
                        <p>Risk Score: <b>{risk_score_display:.1f} / 100</b></p>
                        <p>Actual Class: <b>{'Fraudulent' if actual_label == 1 else 'Legitimate'}</b></p>
                    </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                    <div class='alert-banner alert-success'>
                        <h4>✅ SYSTEM: CLEAN</h4>
                        <p>Fraud Probability: <b>{y_prob:.2%}</b></p>
                        <p>Risk Score: <b>{risk_score_display:.1f} / 100</b></p>
                        <p>Actual Class: <b>{'Fraudulent' if actual_label == 1 else 'Legitimate'}</b></p>
                    </div>
                """, unsafe_allow_html=True)
                
            # Explain local factors textually
            pos_drivers, neg_drivers = shap_manager.explain_local_factors(single_row, top_n=5)
            
            st.markdown("##### 🔴 Top Risk Escalators")
            if pos_drivers:
                for fd in pos_drivers:
                    st.markdown(f"<span class='risk-factor-tag'>{fd['feature']}: {fd['actual_val']:.2f} (+{fd['shap_val']:.3f})</span>", unsafe_allow_html=True)
            else:
                st.markdown("*None*")
                
            st.markdown("##### 🟢 Top Risk Mitigators")
            if neg_drivers:
                for fd in neg_drivers:
                    st.markdown(f"<span class='safe-factor-tag'>{fd['feature']}: {fd['actual_val']:.2f} ({fd['shap_val']:.3f})</span>", unsafe_allow_html=True)
            else:
                st.markdown("*None*")
                
        with col2:
            st.markdown("#### Waterfall Driver Plot")
            fig_waterfall = shap_manager.get_local_waterfall_plot(single_row, y_prob)
            if fig_waterfall is not None:
                st.pyplot(fig_waterfall)
                plt.close(fig_waterfall)
            else:
                st.error("Could not compute waterfall plot for this model.")
                
            # Decision plot or Force Plot in expander
            st.markdown("#### Additional Local Explanations")
            c1, c2 = st.columns(2)
            with c1:
                with st.expander("Show Local Decision Plot"):
                    fig_dec = shap_manager.get_local_decision_plot(single_row)
                    if fig_dec is not None:
                        st.pyplot(fig_dec)
                        plt.close(fig_dec)
            with c2:
                with st.expander("Show Local Force Plot"):
                    fig_force = shap_manager.get_local_force_plot(single_row)
                    if fig_force is not None:
                        st.pyplot(fig_force)
                        plt.close(fig_force)
                        
    with tab2:
        st.markdown("### Global Model Interpretability")
        st.markdown("Understand what features are generally most important across all transaction audits.")
        
        # Calculate SHAP global values on a small sample of test dataset
        # Cache this using Streamlit session state so it doesn't recalculate on every click
        if "global_shap_values" not in st.session_state:
            with st.spinner("Precomputing global SHAP values on 50 test samples..."):
                st.session_state.global_shap_values = shap_manager.compute_shap_values(X_sample)
                st.session_state.global_sample = X_sample
                
        col_g1, col_g2 = st.columns(2)
        
        with col_g1:
            st.markdown("#### Feature Importance Beeswarm Plot")
            fig_beeswarm = shap_manager.get_summary_plot(st.session_state.global_sample)
            st.pyplot(fig_beeswarm)
            plt.close(fig_beeswarm)
            st.markdown("*Beeswarm summary displays both feature importance rank and directional impact of features on predictions.*")
            
        with col_g2:
            st.markdown("#### Feature Importance Mean Absolute Bar Plot")
            fig_bar = shap_manager.get_bar_plot(st.session_state.global_sample)
            st.pyplot(fig_bar)
            plt.close(fig_bar)
            st.markdown("*Bar chart shows the average absolute SHAP value impact for each feature.*")
