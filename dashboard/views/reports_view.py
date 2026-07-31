import streamlit as st
import os
from datetime import datetime
from reports.report_generator import ReportGenerator

def render_reports_view(enhanced_df, db_manager):
    """Renders the Reports and Exporting view."""
    st.markdown("<h1 class='page-title'>Analytical Reports & Exports</h1>", unsafe_allow_html=True)
    st.markdown("<p class='page-subtitle'>Export transaction lists, risk summaries, and models configurations in executive-ready formats.</p>", unsafe_allow_html=True)
    
    st.markdown("### Export Configurations")
    
    col1, col2 = st.columns(2)
    with col1:
        dataset_source = st.selectbox(
            "Select Data Source to Export",
            options=["Fitted Prediction History (SQLite Ledger)", "Enhanced Simulation Dataset (5000 rows)"]
        )
    with col2:
        export_format = st.selectbox(
            "Select Export File Format",
            options=["PDF - Executive Summary Report", "Excel - Styled Spreadsheet", "CSV - Tabular Raw Data"]
        )
        
    st.markdown("### Execute Export Job")
    
    # Generate report trigger
    if st.button("🖨️ Compile and Generate Report", use_container_width=True):
        # Extract target df
        if dataset_source == "Enhanced Simulation Dataset (5000 rows)":
            df_to_export = enhanced_df.copy()
            # Clean column names for Excel/PDF consistency
            df_to_export = df_to_export.rename(columns={'Overall_Risk_Score': 'risk_score', 'Risk_Category': 'risk_category', 'Recommended_Action': 'recommended_action', 'Transaction_Date': 'timestamp'})
            # Ensure timestamp is string for serialization
            df_to_export['timestamp'] = df_to_export['timestamp'].astype(str)
            title = "enhanced_simulation_report"
        else:
            df_to_export = db_manager.get_prediction_history()
            title = "sqlite_prediction_history"
            
        if len(df_to_export) == 0:
            st.error("❌ The selected data source has 0 rows. Cannot generate a report.")
            return
            
        # Initialize generator
        generator = ReportGenerator()
        
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        with st.spinner("Generating document formats..."):
            try:
                if "CSV" in export_format:
                    filename = f"{title}_{timestamp_str}.csv"
                    filepath = generator.generate_csv(df_to_export, filename)
                    mime_type = "text/csv"
                    label = "📥 Download CSV Spreadsheet"
                elif "Excel" in export_format:
                    filename = f"{title}_{timestamp_str}.xlsx"
                    filepath = generator.generate_excel(df_to_export, filename)
                    mime_type = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                    label = "📥 Download Excel Spreadsheet"
                else: # PDF
                    filename = f"{title}_{timestamp_str}.pdf"
                    filepath = generator.generate_pdf(df_to_export, filename)
                    mime_type = "application/pdf"
                    label = "📥 Download Executive PDF Report"
                    
                # Read file for download button
                with open(filepath, "rb") as f:
                    file_bytes = f.read()
                    
                st.success(f"🎉 Report compiled successfully! File name: **{filename}** (Size: {len(file_bytes)/1024:.2f} KB).")
                st.download_button(
                    label=label,
                    data=file_bytes,
                    file_name=filename,
                    mime=mime_type,
                    use_container_width=True
                )
                
            except Exception as e:
                st.error(f"❌ Error compiling report: {str(e)}")
