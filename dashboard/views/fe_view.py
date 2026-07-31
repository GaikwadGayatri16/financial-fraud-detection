import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from feature_engineering.features import compute_cyclical_time_features

def render_fe_view(df):
    """Renders the Feature Engineering view."""
    st.markdown("<h1 class='page-title'>Advanced Feature Engineering</h1>", unsafe_allow_html=True)
    st.markdown("<p class='page-subtitle'>Inspect the transformations, temporal encodings, and domain-level risk indicators engineered for our models.</p>", unsafe_allow_html=True)
    
    # 1. Cyclical time encoding visualization
    st.markdown("### Cyclical Temporal Encoding")
    st.markdown("""
    Machine learning algorithms struggle to understand that hour 23 (11 PM) and hour 0 (12 AM) are adjacent. 
    To preserve temporal continuity, we project the transaction timestamps onto a **2-dimensional circular plane** using sine and cosine transformations:
    
    $$\\text{Hour}_{\\sin} = \\sin\\left(\\frac{2 \\pi \\cdot \\text{Hour}}{24}\\right), \\quad \\text{Hour}_{\\cos} = \\cos\\left(\\frac{2 \\pi \\cdot \\text{Hour}}{24}\\right)$$
    """)
    
    # Compute cyclical features for display
    df_cyclical = compute_cyclical_time_features(df.head(1000))
    
    # Generate scatter plot of sin vs cos for hour
    fig_circle = px.scatter(
        df_cyclical, x='Hour_Sin', y='Hour_Cos',
        color='Transaction_Hour',
        color_continuous_scale=px.colors.sequential.Viridis,
        title="Circular Hourly Mapping (Hour Sin vs Cos)",
        labels={'Hour_Sin': 'Sine Component', 'Hour_Cos': 'Cosine Component', 'Transaction_Hour': 'Hour of Day'}
    )
    fig_circle.update_layout(
        template="plotly_dark",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=20, r=20, t=40, b=20),
        xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
        yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
        height=380
    )
    st.plotly_chart(fig_circle, use_container_width=True)
    
    # 2. Risk Indicators Distribution
    st.markdown("### Domain Risk Dimensions")
    st.markdown("We aggregate multiple operational signals into **4 specialized risk indicators** scaled from 0 (Safe) to 100 (Critical):")
    
    col1, col2 = st.columns(2)
    with col1:
        # Amount Deviation distribution
        fig_dev = px.histogram(
            df, x='Amount_Deviation', color='Fraudulent',
            barmode='overlay', log_y=True,
            title="Amount Deviation Factor (Txn Amount / Hist Avg)",
            color_discrete_map={0: '#10b981', 1: '#ef4444'}
        )
        fig_dev.update_layout(
            template="plotly_dark",
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            height=300
        )
        st.plotly_chart(fig_dev, use_container_width=True)
        
    with col2:
        # Velocity distribution
        fig_vel = px.histogram(
            df, x='Transaction_Velocity', color='Fraudulent',
            barmode='overlay',
            title="Transaction Velocity (Txns in last 24H)",
            color_discrete_map={0: '#10b981', 1: '#ef4444'}
        )
        fig_vel.update_layout(
            template="plotly_dark",
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            height=300
        )
        st.plotly_chart(fig_vel, use_container_width=True)
        
    # Detail on the score computation
    with st.expander("Formula Audit: Risk Indicators Calculation Rules"):
        st.markdown("""
        The risk scores are computed using the following mathematical compositions based on banking domain heuristics:
        
        *   **Location Risk Score**:
            $$\\text{Location Risk} = \\text{IP Risk Score} \\cdot 0.5 + \\min\\left(20.0, \\frac{\\text{Distance From Home}}{5000} \\cdot 20\\right) + \\min\\left(20.0, \\frac{\\text{Geo Velocity}}{100} \\cdot 20\\right) + \\text{High Risk Country} \\cdot 10$$
        *   **Device Risk Score**:
            $$\\text{Device Risk} = 100 - \\text{Device Trust Score} + \\text{Rooted Device} \\cdot 20 + \\text{VPN Used} \\cdot 15 + \\text{Proxy Used} \\cdot 15$$
        *   **Merchant Risk Score**:
            $$\\text{Merchant Risk} = 100 - \\text{Merchant Reputation} + \\text{Merchant Fraud History} \\cdot 30$$
        *   **Behaviour Risk Score**:
            $$\\text{Behaviour Risk} = \\min(40.0, \\text{Amount Deviation} \\cdot 10) + \\min(30.0, \\text{Transaction Velocity} \\cdot 3) + \\text{Peak Hour Flag} \\cdot 15 + \\text{Suspicious Keyword} \\cdot 15$$
        *   **Overall Risk Score**:
            Weighted linear combination of the customer risk profile and individual transaction-level risk scores.
        """)
