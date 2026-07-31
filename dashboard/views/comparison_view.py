import streamlit as st
import pandas as pd
import os
import plotly.express as px

def render_comparison_view():
    """Renders the Model Comparison and Leaderboard view."""
    st.markdown("<h1 class='page-title'>Model Comparison & Leaderboards</h1>", unsafe_allow_html=True)
    st.markdown("<p class='page-subtitle'>Compare performance leaderboards, computational footprints, and operational latency across models.</p>", unsafe_allow_html=True)
    
    leaderboard_path = "saved_models/leaderboard.csv"
    if not os.path.exists(leaderboard_path):
        st.warning("⚠️ No model comparison registry found. Please navigate to the 'Model Training' page and execute the training pipeline first.")
        return
        
    lb_df = pd.read_csv(leaderboard_path)
    
    # 1. Performance Leaderboard Table
    st.markdown("### Performance Leaderboard")
    st.dataframe(
        lb_df[["Model_Name", "F1_Score", "ROC_AUC", "Accuracy", "Precision", "Recall", "Balanced_Accuracy", "MCC", "Training_Time_Sec", "Prediction_Time_Sec"]],
        use_container_width=True
    )
    
    # 2. Charts comparing metrics
    st.markdown("### Metric Comparison Visualizations")
    
    # Compare F1 and ROC AUC
    fig_metrics = px.bar(
        lb_df, x='Model_Name', y=['F1_Score', 'ROC_AUC', 'Recall'],
        barmode='group',
        title="Model Accuracy & Classification Performance Comparison",
        labels={'value': 'Score', 'variable': 'Metric', 'Model_Name': 'Algorithm'},
        color_discrete_sequence=['#6366f1', '#10b981', '#3b82f6']
    )
    fig_metrics.update_layout(
        template="plotly_dark",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=20, r=20, t=40, b=20),
        xaxis=dict(showgrid=False),
        yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
        height=380
    )
    st.plotly_chart(fig_metrics, use_container_width=True)
    
    # 3. Latency vs Accuracy Trade-off
    st.markdown("### Latency vs Accuracy Engineering Trade-off")
    st.markdown("""
    In high-frequency fintech settings, a highly accurate model that takes too long to predict (high latency) is unusable. 
    This plot maps classification accuracy (F1-score) against training and scoring execution times, identifying models in the **optimal operating efficiency zone** (High F1, Low Latency).
    """)
    
    fig_tradeoff = px.scatter(
        lb_df, x='Training_Time_Sec', y='F1_Score',
        text='Model_Name',
        size='Prediction_Time_Sec',
        color='ROC_AUC',
        color_continuous_scale=px.colors.sequential.Bluered,
        labels={'Training_Time_Sec': 'Training Duration (Seconds)', 'F1_Score': 'Classification F1-Score'},
        title="F1-Score vs Training Time (Size = Prediction Latency)"
    )
    fig_tradeoff.update_traces(textposition='top center')
    fig_tradeoff.update_layout(
        template="plotly_dark",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=20, r=20, t=40, b=20),
        xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
        yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
        height=400
    )
    st.plotly_chart(fig_tradeoff, use_container_width=True)
