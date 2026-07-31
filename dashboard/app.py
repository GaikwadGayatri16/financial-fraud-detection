import sys
import os

# Append root directory to system path to resolve imports correctly on Streamlit Cloud
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
from database.db_manager import DBManager

# Import views
from dashboard.views.dashboard_view import render_dashboard
from dashboard.views.explorer_view import render_explorer
from dashboard.views.enhanced_view import render_enhanced_view
from dashboard.views.cleaning_view import render_cleaning_view
from dashboard.views.eda_view import render_eda_view
from dashboard.views.fe_view import render_fe_view
from dashboard.views.training_view import render_training_view
from dashboard.views.comparison_view import render_comparison_view
from dashboard.views.evaluation_view import render_evaluation_view
from dashboard.views.explainability_view import render_explainability_view
from dashboard.views.prediction_view import render_prediction_view
from dashboard.views.analytics_view import render_analytics_view
from dashboard.views.history_view import render_history_view
from dashboard.views.reports_view import render_reports_view
from dashboard.views.settings_view import render_settings_view

# Configure Streamlit Page
st.set_page_config(
    page_title="Financial Fraud Risk Analytics",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load Custom CSS Style
def load_css():
    css_path = os.path.join(os.path.dirname(__file__), "assets", "custom_style.css")
    if os.path.exists(css_path):
        with open(css_path, "r") as f:
            css = f.read()
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

load_css()

# Cache Raw Dataset Loading
@st.cache_data
def load_raw_dataset(path):
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame()

# Cache Enhanced Dataset Loading
@st.cache_data
def load_enhanced_dataset(path):
    if os.path.exists(path):
        df = pd.read_csv(path)
        # Parse timestamp
        df['Transaction_Date'] = pd.to_datetime(df['Transaction_Date'])
        return df
    return pd.DataFrame()

# Initialize DB Manager
db_manager = DBManager()

# Paths
raw_path = "data/financial_fraud_detection_dataset.csv"
enhanced_path = "enhanced_data/enhanced_financial_fraud_dataset.csv"

# Load Datasets
raw_df = load_raw_dataset(raw_path)
enhanced_df = load_enhanced_dataset(enhanced_path)

# Sidebar Branding
st.sidebar.markdown("<h2 style='text-align: center; color: #6366f1; margin-bottom: 2px;'>🛡️ Fraud Guard</h2>", unsafe_allow_html=True)
st.sidebar.markdown("<p style='text-align: center; color: #94a3b8; font-size: 11px; margin-bottom: 25px;'>Risk Analytics Platform</p>", unsafe_allow_html=True)

# Navigation Menu Options (Core 6 Pages)
page_selection = st.sidebar.radio(
    "Navigation System",
    options=[
        "🛡️ Executive Dashboard",
        "📂 Data Engineering Hub",
        "⚙️ Model Arena & Tuning",
        "🔮 Explainable AI (XAI)",
        "🚀 Live Operations",
        "🔧 System Settings"
    ]
)

# Route to active view with internal tab structures
if page_selection == "🛡️ Executive Dashboard":
    render_dashboard(enhanced_df, db_manager)
    
elif page_selection == "📂 Data Engineering Hub":
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Raw Explorer", 
        "📈 Enhanced Profile", 
        "🧼 Preprocessing & Cleaning", 
        "🔍 Visual EDA", 
        "🔄 Cyclical Encodings"
    ])
    with tab1:
        render_explorer(raw_df)
    with tab2:
        render_enhanced_view(enhanced_df)
    with tab3:
        render_cleaning_view(enhanced_df)
    with tab4:
        render_eda_view(enhanced_df)
    with tab5:
        render_fe_view(enhanced_df)
        
elif page_selection == "⚙️ Model Arena & Tuning":
    tab1, tab2, tab3 = st.tabs([
        "🚀 Balancing & Training", 
        "🏆 Model Leaderboards", 
        "📈 Diagnostic Curves"
    ])
    with tab1:
        render_training_view(enhanced_df)
    with tab2:
        render_comparison_view()
    with tab3:
        render_evaluation_view()
        
elif page_selection == "🔮 Explainable AI (XAI)":
    # Let Explainability view manage its internal tabs (Local and Global explanations)
    render_explainability_view()
    
elif page_selection == "🚀 Live Operations":
    tab1, tab2, tab3, tab4 = st.tabs([
        "🔍 Real-Time Audit", 
        "🗺️ Geographic Exposure", 
        "💾 SQLite Audit Logs", 
        "🖨️ Analytical Reports"
    ])
    with tab1:
        render_prediction_view(db_manager)
    with tab2:
        render_analytics_view(enhanced_df)
    with tab3:
        render_history_view(db_manager)
    with tab4:
        render_reports_view(enhanced_df, db_manager)
        
elif page_selection == "🔧 System Settings":
    render_settings_view()
