import streamlit as st
import pandas as pd
import plotly.express as px

def render_analytics_view(df):
    """Renders the advanced Fraud Analytics and Map view."""
    st.markdown("<h1 class='page-title'>Fraud Exposure & Geographic Analytics</h1>", unsafe_allow_html=True)
    st.markdown("<p class='page-subtitle'>Inspect monetary exposure, regional fraud clusters, and operational vulnerability vectors.</p>", unsafe_allow_html=True)
    
    # Exposure calculations
    total_exposure = df[df['Fraudulent'] == 1]['Transaction_Amount'].sum()
    avg_fraud_amount = df[df['Fraudulent'] == 1]['Transaction_Amount'].mean()
    normal_spend = df[df['Fraudulent'] == 0]['Transaction_Amount'].sum()
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"""
            <div class='kpi-card kpi-danger'>
                <div class='kpi-lbl'>Total Fraud Exposure</div>
                <div class='kpi-val'>₹{total_exposure:,.2f}</div>
                <div class='kpi-sub'>Monetary value flagged fraudulent</div>
            </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
            <div class='kpi-card kpi-warning'>
                <div class='kpi-lbl'>Average Fraud Transaction</div>
                <div class='kpi-val'>₹{avg_fraud_amount:,.2f}</div>
                <div class='kpi-sub'>Normal spend avg: ₹{df[df['Fraudulent'] == 0]['Transaction_Amount'].mean():.2f}</div>
            </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
            <div class='kpi-card kpi-success'>
                <div class='kpi-lbl'>Legitimate Volume</div>
                <div class='kpi-val'>₹{normal_spend:,.2f}</div>
                <div class='kpi-sub'>Successfully cleared transactions</div>
            </div>
        """, unsafe_allow_html=True)
        
    st.markdown("### Regional Fraud Clusters (Geographic Heatmap)")
    st.markdown("This map plots transaction locations. Red bubbles denote flagged fraudulent alerts, with bubble size proportional to the transaction amount.")
    
    # Plotly Scatter Mapbox (Using free open-street-map tiles)
    df_map = df.copy()
    df_map['Alert_Status'] = df_map['Fraudulent'].map({0: 'Legitimate', 1: 'Fraudulent'})
    
    fig_map = px.scatter_mapbox(
        df_map,
        lat="Latitude",
        lon="Longitude",
        color="Alert_Status",
        size="Transaction_Amount",
        hover_name="City",
        hover_data=["Transaction_ID", "Merchant_Category", "Overall_Risk_Score"],
        color_discrete_map={'Legitimate': '#10b981', 'Fraudulent': '#ef4444'},
        zoom=3.8,
        center={"lat": 20.5937, "lon": 78.9629}, # Center of India
        mapbox_style="open-street-map"
    )
    fig_map.update_layout(
        template="plotly_dark",
        margin=dict(l=0, r=0, t=10, b=10),
        height=450,
        legend=dict(x=0.02, y=0.95, bgcolor='rgba(15,23,42,0.8)')
    )
    st.plotly_chart(fig_map, use_container_width=True)
    
    # Risk parameters by region
    st.markdown("### Regional Risk Profiles")
    col_chart1, col_chart2 = st.columns(2)
    
    with col_chart1:
        st.markdown("#### High-Risk States Leaderboard")
        state_risk = df.groupby('State')['Fraudulent'].sum().reset_index()
        state_risk = state_risk.sort_values(by='Fraudulent', ascending=False)
        
        fig_state = px.bar(
            state_risk, x='Fraudulent', y='State',
            orientation='h',
            labels={'Fraudulent': 'Flagged Alerts', 'State': 'State'},
            color_discrete_sequence=['#ef4444']
        )
        fig_state.update_layout(
            template="plotly_dark",
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
            yaxis=dict(showgrid=False),
            height=300
        )
        st.plotly_chart(fig_state, use_container_width=True)
        
    with col_chart2:
        st.markdown("#### Network Risk Indicator Volumes")
        # Counts of VPN, Proxy, Public Wifi
        vpn_counts = df['VPN_Used'].sum()
        proxy_counts = df['Proxy_Used'].sum()
        wifi_counts = df['Public_Wifi'].sum()
        rooted_counts = df['Rooted_Device'].sum()
        
        network_df = pd.DataFrame({
            "Risk Indicator": ["VPN Used", "Proxy Used", "Public Wifi", "Rooted Device"],
            "Count": [vpn_counts, proxy_counts, wifi_counts, rooted_counts]
        })
        
        fig_net = px.bar(
            network_df, x='Risk Indicator', y='Count',
            color='Risk Indicator',
            color_discrete_sequence=px.colors.qualitative.Pastel
        )
        fig_net.update_layout(
            template="plotly_dark",
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            xaxis=dict(showgrid=False),
            yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
            height=300,
            showlegend=False
        )
        st.plotly_chart(fig_net, use_container_width=True)
