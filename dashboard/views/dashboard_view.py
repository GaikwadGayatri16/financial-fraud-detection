import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

def render_dashboard(df, db_manager):
    """Renders the Executive Dashboard view."""
    st.markdown("<h1 class='page-title'>Executive Risk & Fraud Dashboard</h1>", unsafe_allow_html=True)
    st.markdown("<p class='page-subtitle'>Enterprise-level real-time transaction monitoring and systemic fraud indicators.</p>", unsafe_allow_html=True)
    
    # Calculate stats
    total_tx = len(df)
    fraud_tx = df[df['Fraudulent'] == 1]
    total_fraud = len(fraud_tx)
    fraud_rate = (total_fraud / total_tx) * 100 if total_tx > 0 else 0.0
    avg_risk = df['Overall_Risk_Score'].mean() if 'Overall_Risk_Score' in df.columns else 0.0
    
    # Critical cases (Risk Score > 85)
    critical_count = len(df[df['Overall_Risk_Score'] >= 85])
    
    # Display KPIs in custom styled HTML blocks
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
            <div class='kpi-card'>
                <div class='kpi-lbl'>Total Transactions</div>
                <div class='kpi-val'>{total_tx:,}</div>
                <div class='kpi-sub'>All audited records</div>
            </div>
        """, unsafe_allow_html=True)
        
    with col2:
        st.markdown(f"""
            <div class='kpi-card kpi-danger'>
                <div class='kpi-lbl'>Fraudulent Alerts</div>
                <div class='kpi-val'>{total_fraud:,}</div>
                <div class='kpi-sub'>Fraud Rate: {fraud_rate:.2f}%</div>
            </div>
        """, unsafe_allow_html=True)
        
    with col3:
        st.markdown(f"""
            <div class='kpi-card kpi-warning'>
                <div class='kpi-lbl'>Systemic Risk Index</div>
                <div class='kpi-val'>{avg_risk:.1f}</div>
                <div class='kpi-sub'>Average risk score (0-100)</div>
            </div>
        """, unsafe_allow_html=True)
        
    with col4:
        st.markdown(f"""
            <div class='kpi-card kpi-danger'>
                <div class='kpi-lbl'>Critical Risk Cases</div>
                <div class='kpi-val'>{critical_count:,}</div>
                <div class='kpi-sub'>Require immediate block</div>
            </div>
        """, unsafe_allow_html=True)
        
    # Layout splits
    c_left, c_right = st.columns([2, 1])
    
    with c_left:
        st.markdown("### Fraud Alert Trend Over Time")
        # Group by date (convert date to string format yyyy-mm-dd)
        df_time = df.copy()
        df_time['Date_Day'] = df_time['Transaction_Date'].dt.date
        df_trend = df_time.groupby('Date_Day')['Fraudulent'].sum().reset_index()
        df_trend = df_trend.sort_values(by='Date_Day')
        
        fig_trend = px.line(
            df_trend, x='Date_Day', y='Fraudulent',
            labels={'Date_Day': 'Date', 'Fraudulent': 'Flagged Alerts'},
            markers=True,
            color_discrete_sequence=['#ef4444']
        )
        fig_trend.update_layout(
            template="plotly_dark",
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            margin=dict(l=20, r=20, t=20, b=20),
            xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
            yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
            height=300
        )
        st.plotly_chart(fig_trend, use_container_width=True)
        
    with c_right:
        st.markdown("### System Health Gauge")
        # System risk gauge
        fig_gauge = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = avg_risk,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Average Risk Rating", 'font': {'size': 14, 'color': '#94a3b8'}},
            gauge = {
                'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "#f8fafc"},
                'bar': {'color': "#3b82f6"},
                'bgcolor': "rgba(30, 41, 59, 0.5)",
                'borderwidth': 1,
                'bordercolor': "rgba(255, 255, 255, 0.1)",
                'steps': [
                    {'range': [0, 30], 'color': 'rgba(16, 185, 129, 0.15)'},
                    {'range': [30, 70], 'color': 'rgba(245, 158, 11, 0.15)'},
                    {'range': [70, 100], 'color': 'rgba(239, 68, 68, 0.15)'}
                ],
                'threshold': {
                    'line': {'color': "#ef4444", 'width': 3},
                    'thickness': 0.75,
                    'value': 80
                }
            }
        ))
        
        fig_gauge.update_layout(
            template="plotly_dark",
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            margin=dict(l=20, r=20, t=40, b=20),
            height=280
        )
        st.plotly_chart(fig_gauge, use_container_width=True)
        
    # Real-time Alert feed
    st.markdown("### Real-Time Suspicious Transaction Queue")
    # Show top 5 highest risk transactions
    high_risk_queue = df.sort_values(by='Overall_Risk_Score', ascending=False).head(5)
    
    # Format table for high risk queue
    queue_data = []
    for idx, row in high_risk_queue.iterrows():
        # Dot HTML
        score = row['Overall_Risk_Score']
        if score >= 85:
            dot = "<span class='status-dot dot-red'></span>Critical"
        elif score >= 60:
            dot = "<span class='status-dot dot-orange'></span>High"
        else:
            dot = "<span class='status-dot dot-green'></span>Low"
            
        queue_data.append({
            "Transaction ID": row['Transaction_ID'],
            "Customer ID": row['Customer_ID'],
            "Date": row['Transaction_Date'].strftime("%Y-%m-%d %H:%M"),
            "Merchant Category": row['Merchant_Category'],
            "Amount (INR)": f"{row['Transaction_Amount']:,.2f}",
            "Risk Score": f"{score:.1f}",
            "Risk Level": dot,
            "Action": row['Risk_Category']
        })
        
    queue_df = pd.DataFrame(queue_data)
    # Streamlit Markdown Table to support HTML Status Dots
    st.write(
        queue_df.to_html(escape=False, index=False, classes='stTable'), 
        unsafe_allow_html=True
    )
