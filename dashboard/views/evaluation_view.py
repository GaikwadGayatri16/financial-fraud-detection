import streamlit as st
import os
import joblib
import numpy as np
import pandas as pd
from models.model_wrapper import load_model
from evaluation.metrics import (
    calculate_all_metrics,
    plot_confusion_matrix_plotly,
    plot_roc_curve_plotly,
    plot_pr_curve_plotly,
    plot_calibration_curve_plotly,
    plot_learning_curve_plotly
)

def render_evaluation_view():
    """Renders the detailed Model Evaluation view."""
    st.markdown("<h1 class='page-title'>Model Diagnostics & Evaluation</h1>", unsafe_allow_html=True)
    st.markdown("<p class='page-subtitle'>Inspect classification metrics, reliability thresholds, and error rates for each trained candidate.</p>", unsafe_allow_html=True)
    
    saved_models_dir = "saved_models"
    X_test_path = os.path.join(saved_models_dir, "X_test.pkl")
    y_test_path = os.path.join(saved_models_dir, "y_test.pkl")
    leaderboard_path = os.path.join(saved_models_dir, "leaderboard.csv")
    
    if not (os.path.exists(X_test_path) and os.path.exists(y_test_path)):
        st.warning("⚠️ No model evaluation files found. Please train models first using the 'Model Training' page.")
        return
        
    # Load test data
    X_test = joblib.load(X_test_path)
    y_test = joblib.load(y_test_path)
    
    # Get list of trained models from leaderboard or folder
    if os.path.exists(leaderboard_path):
        lb_df = pd.read_csv(leaderboard_path)
        trained_models_names = lb_df["Model_Name"].tolist()
    else:
        # Fallback to file names
        files = os.listdir(saved_models_dir)
        trained_models_names = [
            f.replace("model_", "").replace(".pkl", "").replace("_", " ").title()
            for f in files if f.startswith("model_")
        ]
        
    if not trained_models_names:
        st.warning("⚠️ No individual model weights found in the directory.")
        return
        
    selected_model_name = st.selectbox(
        "Select Model to Diagnose",
        options=trained_models_names,
        help="Select a model to view its detailed performance reports."
    )
    
    # Load model object
    model_file_name = f"model_{selected_model_name.replace(' ', '_').lower()}.pkl"
    model_path = os.path.join(saved_models_dir, model_file_name)
    
    if not os.path.exists(model_path):
        st.error(f"Could not load weights for {selected_model_name} at {model_path}.")
        return
        
    with st.spinner(f"Loading {selected_model_name} and generating diagnostic predictions..."):
        try:
            model = load_model(model_path)
            
            # Predict
            y_pred = model.predict(X_test)
            
            # Probability prediction
            if hasattr(model, "predict_proba"):
                y_prob = model.predict_proba(X_test)[:, 1]
            else:
                if hasattr(model, "decision_function"):
                    scores = model.decision_function(X_test)
                    y_prob = 1.0 / (1.0 + np.exp(-scores))
                else:
                    y_prob = y_pred.astype(float)
                    
            # Calculate all metrics
            metrics = calculate_all_metrics(y_test, y_pred, y_prob)
            
        except Exception as e:
            st.error(f"Error during model inference: {str(e)}")
            return
            
    # Display Metrics in cards
    st.markdown("### Performance Card Summary")
    
    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    with m_col1:
        st.metric("F1-Score", f"{metrics['F1_Score']:.4f}", help="Harmonic mean of precision and recall.")
        st.metric("Sensitivity (Recall)", f"{metrics['Sensitivity']:.4f}", help="True positive rate. Percentage of actual fraud cases caught.")
    with m_col2:
        st.metric("ROC-AUC", f"{metrics['ROC_AUC']:.4f}", help="Area Under the ROC Curve. General model classification strength.")
        st.metric("Specificity", f"{metrics['Specificity']:.4f}", help="True negative rate. Percentage of legitimate cases correctly marked safe.")
    with m_col3:
        st.metric("Precision", f"{metrics['Precision']:.4f}", help="Positive predictive value. Percentage of alerts that are real fraud.")
        st.metric("Balanced Accuracy", f"{metrics['Balanced_Accuracy']:.4f}", help="Average of recall and specificity.")
    with m_col4:
        st.metric("Accuracy", f"{metrics['Accuracy']:.4f}", help="Overall proportion of correct predictions.")
        st.metric("Matthews Corr (MCC)", f"{metrics['MCC']:.4f}", help="Correlation coefficient between actual and predicted classes (-1 to 1).")
        
    st.markdown(f"**Confusion Audit**: True Negatives (Legit caught): **{metrics['True_Negatives']:,}** | False Alerts (Legit flagged): **{metrics['False_Positives']:,}** | Missed Fraud: **{metrics['False_Negatives']:,}** | Caught Fraud: **{metrics['True_Positives']:,}**")
    
    # Display Curve Plots
    st.markdown("### Operational Charts & Diagnostic Curves")
    
    c_col1, c_col2 = st.columns(2)
    with c_col1:
        # Confusion matrix
        fig_cm = plot_confusion_matrix_plotly(y_test, y_pred)
        st.plotly_chart(fig_cm, use_container_width=True)
        
        # PR Curve
        fig_pr = plot_pr_curve_plotly(y_test, y_prob)
        st.plotly_chart(fig_pr, use_container_width=True)
        
    with c_col2:
        # ROC Curve
        fig_roc = plot_roc_curve_plotly(y_test, y_prob)
        st.plotly_chart(fig_roc, use_container_width=True)
        
        # Calibration reliability curve
        fig_cal = plot_calibration_curve_plotly(y_test, y_prob)
        st.plotly_chart(fig_cal, use_container_width=True)
        
    # Learning curve (optional, expander because it requires training and takes longer)
    st.markdown("### Model Scalability Check")
    with st.expander("Generate Learning Curve (Requires CV training runs on data sample)"):
        with st.spinner("Executing sample CV runs to fit learning curve..."):
            try:
                # Sample dataset to speed it up
                sample_size = min(3000, len(X_test))
                fig_learn = plot_learning_curve_plotly(model, X_test.head(sample_size), y_test.head(sample_size))
                st.plotly_chart(fig_learn, use_container_width=True)
            except Exception as e:
                st.error(f"Error drawing learning curve: {str(e)}")
                
    # Model Footprint Summary
    st.markdown("### Model Footprint Details")
    detail_col1, detail_col2, detail_col3 = st.columns(3)
    detail_col1.metric("Memory Footprint", f"{metrics['Memory_Usage_MB']} MB")
    detail_col2.metric("Fit Duration", f"{metrics['Training_Time_Sec']} Seconds")
    detail_col3.metric("Prediction Latency (Test Set)", f"{metrics['Prediction_Time_Sec']:.4f} Seconds")
