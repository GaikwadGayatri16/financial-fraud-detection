import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

def render_eda_view(df):
    """Renders the Exploratory Data Analysis view with Plotly charts."""
    st.markdown("<h1 class='page-title'>Exploratory Data Analysis</h1>", unsafe_allow_html=True)
    st.markdown("<p class='page-subtitle'>Uncover hidden trends, transactional distributions, and key risk correlations across dimensions.</p>", unsafe_allow_html=True)
    
    # 1. Sidebar/Top Filters for EDA
    st.markdown("### Interactive Dashboard Filters")
    col_f1, col_f2, col_f3 = st.columns(3)
    
    with col_f1:
        genders = ["All"] + df['Gender'].unique().tolist()
        sel_gender = st.selectbox("Filter Gender", options=genders)
    with col_f2:
        segments = ["All"] + df['Customer_Segment'].unique().tolist()
        sel_segment = st.selectbox("Filter Customer Segment", options=segments)
    with col_f3:
        risk_cats = ["All"] + df['Risk_Category'].unique().tolist()
        sel_risk = st.selectbox("Filter Risk Category", options=risk_cats)
        
    # Apply filters
    filtered_df = df.copy()
    if sel_gender != "All":
        filtered_df = filtered_df[filtered_df['Gender'] == sel_gender]
    if sel_segment != "All":
        filtered_df = filtered_df[filtered_df['Customer_Segment'] == sel_segment]
    if sel_risk != "All":
        filtered_df = filtered_df[filtered_df['Risk_Category'] == sel_risk]
        
    st.markdown(f"**Analyzing {len(filtered_df):,} records under active filters**")
    
    # Row 1: Fraud Distribution and Risk Category Distribution
    r1_left, r1_right = st.columns(2)
    
    with r1_left:
        st.markdown("#### Fraud Distribution")
        fraud_counts = filtered_df['Fraudulent'].value_counts().reset_index()
        fraud_counts['Label'] = fraud_counts['Fraudulent'].map({0: 'Legitimate', 1: 'Fraudulent'})
        
        fig_pie = px.pie(
            fraud_counts, values='count', names='Label',
            hole=0.4,
            color='Label',
            color_discrete_map={'Legitimate': '#10b981', 'Fraudulent': '#ef4444'}
        )
        fig_pie.update_layout(
            template="plotly_dark",
            paper_bgcolor='rgba(0,0,0,0)',
            margin=dict(l=20, r=20, t=20, b=20),
            height=300
        )
        st.plotly_chart(fig_pie, use_container_width=True)
        
    with r1_right:
        st.markdown("#### Risk Category Distribution")
        risk_counts = filtered_df['Risk_Category'].value_counts().reset_index()
        
        # Color mapping for risk categories
        color_map = {'Low': '#10b981', 'Medium': '#3b82f6', 'High': '#f59e0b', 'Critical': '#ef4444'}
        
        fig_risk_bar = px.bar(
            risk_counts, x='Risk_Category', y='count',
            color='Risk_Category',
            color_discrete_map=color_map,
            category_orders={'Risk_Category': ['Low', 'Medium', 'High', 'Critical']}
        )
        fig_risk_bar.update_layout(
            template="plotly_dark",
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            margin=dict(l=20, r=20, t=20, b=20),
            xaxis=dict(showgrid=False),
            yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
            height=300,
            showlegend=False
        )
        st.plotly_chart(fig_risk_bar, use_container_width=True)
        
    # Row 2: Amount Distribution and Fraud by Category
    r2_left, r2_right = st.columns(2)
    
    with r2_left:
        st.markdown("#### Transaction Amount Distribution")
        fig_hist = px.histogram(
            filtered_df, x='Transaction_Amount', color='Fraudulent',
            marginal="box",
            barmode="overlay",
            nbins=50,
            log_y=True,
            labels={'Transaction_Amount': 'Amount (INR)', 'count': 'Transaction Count (Log Scale)'},
            color_discrete_map={0: '#10b981', 1: '#ef4444'}
        )
        fig_hist.update_layout(
            template="plotly_dark",
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            margin=dict(l=20, r=20, t=20, b=20),
            xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
            yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
            height=320
        )
        st.plotly_chart(fig_hist, use_container_width=True)
        
    with r2_right:
        st.markdown("#### Fraud Alerts by Merchant Category")
        merch_df = filtered_df.groupby(['Merchant_Category', 'Fraudulent']).size().reset_index(name='Volume')
        merch_df['Status'] = merch_df['Fraudulent'].map({0: 'Legitimate', 1: 'Fraudulent'})
        
        fig_merch = px.bar(
            merch_df, x='Merchant_Category', y='Volume', color='Status',
            barmode='group',
            color_discrete_map={'Legitimate': '#10b981', 'Fraudulent': '#ef4444'}
        )
        fig_merch.update_layout(
            template="plotly_dark",
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            margin=dict(l=20, r=20, t=20, b=20),
            xaxis=dict(showgrid=False),
            yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
            height=320
        )
        st.plotly_chart(fig_merch, use_container_width=True)
        
    # Row 3: Device Type & Payment Method
    r3_left, r3_right = st.columns(2)
    
    with r3_left:
        st.markdown("#### Fraud Distribution by Device Type")
        dev_df = filtered_df.groupby(['Device_Type', 'Fraudulent']).size().reset_index(name='Volume')
        dev_df['Status'] = dev_df['Fraudulent'].map({0: 'Legitimate', 1: 'Fraudulent'})
        
        fig_dev = px.bar(
            dev_df, x='Device_Type', y='Volume', color='Status',
            barmode='stack',
            color_discrete_map={'Legitimate': '#10b981', 'Fraudulent': '#ef4444'}
        )
        fig_dev.update_layout(
            template="plotly_dark",
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            margin=dict(l=20, r=20, t=20, b=20),
            xaxis=dict(showgrid=False),
            yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
            height=320
        )
        st.plotly_chart(fig_dev, use_container_width=True)
        
    with r3_right:
        st.markdown("#### Fraud Distribution by Payment Method")
        pay_df = filtered_df.groupby(['Payment_Method', 'Fraudulent']).size().reset_index(name='Volume')
        pay_df['Status'] = pay_df['Fraudulent'].map({0: 'Legitimate', 1: 'Fraudulent'})
        
        fig_pay = px.bar(
            pay_df, x='Payment_Method', y='Volume', color='Status',
            barmode='group',
            color_discrete_map={'Legitimate': '#10b981', 'Fraudulent': '#ef4444'}
        )
        fig_pay.update_layout(
            template="plotly_dark",
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            margin=dict(l=20, r=20, t=20, b=20),
            xaxis=dict(showgrid=False),
            yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
            height=320
        )
        st.plotly_chart(fig_pay, use_container_width=True)
        
    # Row 4: Fraud by Time and Correlation Heatmap
    r4_left, r4_right = st.columns(2)
    
    with r4_left:
        st.markdown("#### Fraud Activity Hourly Signature")
        time_df = filtered_df.groupby(['Transaction_Hour', 'Fraudulent']).size().reset_index(name='Volume')
        time_df['Status'] = time_df['Fraudulent'].map({0: 'Legitimate', 1: 'Fraudulent'})
        
        fig_time = px.line(
            time_df, x='Transaction_Hour', y='Volume', color='Status',
            markers=True,
            color_discrete_map={'Legitimate': '#10b981', 'Fraudulent': '#ef4444'}
        )
        fig_time.update_layout(
            template="plotly_dark",
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            margin=dict(l=20, r=20, t=20, b=20),
            xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', dtick=2),
            yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
            height=320
        )
        st.plotly_chart(fig_time, use_container_width=True)
        
    with r4_right:
        st.markdown("#### Correlation Analysis Matrix")
        # Compute correlation on a key subset of numeric features
        corr_cols = [
            'Transaction_Amount', 'Customer_Age', 'Credit_Score', 'Distance_From_Home',
            'IP_Risk_Score', 'Device_Trust_Score', 'Merchant_Reputation', 
            'Authentication_Score', 'Overall_Risk_Score', 'Fraudulent'
        ]
        
        corr_matrix = filtered_df[corr_cols].corr()
        
        fig_corr = px.imshow(
            corr_matrix,
            text_auto=".2f",
            aspect="auto",
            color_continuous_scale="RdBu",
            zmin=-1.0, zmax=1.0
        )
        fig_corr.update_layout(
            template="plotly_dark",
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            margin=dict(l=20, r=20, t=20, b=20),
            height=320
        )
        st.plotly_chart(fig_corr, use_container_width=True)
