import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from preprocessing.data_preprocessing import DataPreprocessor

def render_cleaning_view(df):
    """Renders the Data Cleaning and Preprocessing view."""
    st.markdown("<h1 class='page-title'>Data Cleaning & Preprocessing Pipeline</h1>", unsafe_allow_html=True)
    st.markdown("<p class='page-subtitle'>Audit data anomalies, identify outliers, and inspect preprocessing transformers.</p>", unsafe_allow_html=True)
    
    # 1. Missing values analysis
    st.markdown("### Missing Value Analysis")
    missing_counts = df.isnull().sum()
    missing_df = pd.DataFrame({"Feature": missing_counts.index, "Missing_Count": missing_counts.values})
    missing_df["Missing_Percentage"] = (missing_df["Missing_Count"] / len(df)) * 100
    
    # Filter only features with missing values or display clean status
    missing_features = missing_df[missing_df["Missing_Count"] > 0]
    if len(missing_features) > 0:
        fig_miss = px.bar(missing_features, x='Feature', y='Missing_Percentage',
                          title="Missing Value Percentage by Column",
                          labels={'Missing_Percentage': 'Missing (%)'},
                          color_discrete_sequence=['#f59e0b'])
        st.plotly_chart(fig_miss, use_container_width=True)
    else:
        st.success("🎉 Data Integrity Check: No missing values detected in the enhanced dataset.")
        
    # 2. Duplicate Removal Log
    st.markdown("### Duplicate Auditing")
    if 'Transaction_ID' in df.columns:
        duplicate_count = df.duplicated(subset=['Transaction_ID']).sum()
        if duplicate_count > 0:
            st.warning(f"⚠️ Detected {duplicate_count} duplicate Transaction ID entries. The preprocessor pipeline automatically retains only the first occurrence.")
        else:
            st.success("✅ Unique Key Verification: All Transaction IDs are unique. No duplicates found.")
            
    # 3. Outlier Detection (using IQR)
    st.markdown("### Outlier Detection (Interquartile Range)")
    st.markdown("We monitor outliers in monetary values and spatial coordinates using the standard IQR filter rule ($\pm 3.0 \times IQR$).")
    
    preprocessor = DataPreprocessor()
    amt_outliers = preprocessor.detect_outliers_iqr(df, "Transaction_Amount")
    dist_outliers = preprocessor.detect_outliers_iqr(df, "Distance_From_Home")
    
    col1, col2 = st.columns(2)
    with col1:
        # Boxplot of Transaction Amount
        fig_box_amt = px.box(df, y='Transaction_Amount', points="outliers",
                             title="Transaction Amount Outlier Profile",
                             color_discrete_sequence=['#3b82f6'])
        st.plotly_chart(fig_box_amt, use_container_width=True)
        st.metric("Amount Outliers Detected", f"{amt_outliers.sum()} rows", f"{(amt_outliers.sum()/len(df)*100):.2f}% of data")
        
    with col2:
        # Boxplot of Distance
        fig_box_dist = px.box(df, y='Distance_From_Home', points="outliers",
                              title="Distance from Home Outlier Profile",
                              color_discrete_sequence=['#ec4899'])
        st.plotly_chart(fig_box_dist, use_container_width=True)
        st.metric("Distance Outliers Detected", f"{dist_outliers.sum()} rows", f"{(dist_outliers.sum()/len(df)*100):.2f}% of data")
        
    # 4. Preprocessing workflow details
    st.markdown("### Preprocessing Execution Log")
    with st.expander("Show Active Preprocessing Configurations"):
        st.markdown("""
        The `DataPreprocessor` class executes the following sequential steps on raw input records:
        1. **Missing Value Imputation**:
           - Numerical variables are imputed using their historical **Median** value.
           - Categorical variables are imputed using their **Most Frequent** (mode) category.
        2. **Numerical Feature Scaling**:
           - Uses a `RobustScaler` pipeline. RobustScaler uses quartile ranges ($IQR$) for scaling rather than mean/std, making it highly robust to the transaction amount outliers identified above.
        3. **Categorical Variable Encoding**:
           - Categorical features are encoded using `LabelEncoder`.
           - The encoder fits on categories plus an added `Unknown` label. This guarantees that if a new user enters an unseen browser, city, or merchant category in the real-time prediction screen, the model will run smoothly without throwing an out-of-vocabulary error.
        """)
