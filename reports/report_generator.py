import os
import pandas as pd
from datetime import datetime
import yaml

# Imports for PDF generation
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch

# Imports for Excel generation
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.utils.dataframe import dataframe_to_rows

from utils.logger import setup_logger

logger = setup_logger("report_generator", "report_generator.log")

class ReportGenerator:
    def __init__(self, config_path="config/config.yaml"):
        self.config_path = config_path
        self.reports_dir = "reports"
        self.load_config()
        os.makedirs(self.reports_dir, exist_ok=True)
        
    def load_config(self):
        if os.path.exists(self.config_path):
            with open(self.config_path, "r") as f:
                config = yaml.safe_load(f)
                self.reports_dir = config.get("paths", {}).get("reports_dir", self.reports_dir)

    def generate_csv(self, df, filename):
        """Generates a CSV report."""
        filepath = os.path.join(self.reports_dir, filename)
        df.to_csv(filepath, index=False)
        logger.info(f"CSV report generated at {filepath}")
        return filepath
        
    def generate_excel(self, df, filename):
        """Generates a styled Excel spreadsheet report."""
        filepath = os.path.join(self.reports_dir, filename)
        wb = Workbook()
        ws = wb.active
        ws.title = "Prediction History"
        
        # Enable grid lines
        ws.views.sheetView[0].showGridLines = True
        
        # Styles
        header_font = Font(name="Arial", size=11, bold=True, color="FFFFFF")
        header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
        title_font = Font(name="Arial", size=16, bold=True, color="1F4E78")
        data_font = Font(name="Arial", size=10)
        
        thin_border = Border(
            left=Side(style='thin', color='DDDDDD'),
            right=Side(style='thin', color='DDDDDD'),
            top=Side(style='thin', color='DDDDDD'),
            bottom=Side(style='thin', color='DDDDDD')
        )
        
        # Title block
        ws["A1"] = "Financial Fraud Detection - Risk Analytics Platform"
        ws["A1"].font = title_font
        ws.merge_cells("A1:G1")
        ws.row_dimensions[1].height = 30
        
        ws["A2"] = f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        ws["A2"].font = Font(name="Arial", size=10, italic=True)
        ws.merge_cells("A2:G2")
        ws.row_dimensions[2].height = 18
        
        # Summary statistics
        total = len(df)
        fraud = df['prediction'].sum() if 'prediction' in df.columns else 0
        avg_risk = df['risk_score'].mean() if 'risk_score' in df.columns else 0.0
        
        ws["A4"] = "Summary Statistics:"
        ws["A4"].font = Font(name="Arial", size=11, bold=True)
        ws["A5"] = f"Total Transactions Evaluated: {total}"
        ws["A6"] = f"Flagged Fraudulent Cases: {fraud} ({(fraud/total*100):.2f}% if total > 0 else 0)" if total > 0 else "Flagged Fraudulent Cases: 0"
        ws["A7"] = f"Average System Risk Score: {avg_risk:.2f}"
        for row in [5, 6, 7]:
            ws[f"A{row}"].font = Font(name="Arial", size=10)
            
        # Add a blank row
        start_row = 9
        
        # Load DataFrame rows
        # Drop columns not suitable for report if needed
        report_df = df.copy()
        
        # Add headers
        for col_idx, col_name in enumerate(report_df.columns, start=1):
            cell = ws.cell(row=start_row, column=col_idx, value=str(col_name).replace("_", " ").upper())
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center", vertical="center")
            cell.border = thin_border
            
        ws.row_dimensions[start_row].height = 24
        
        # Add data
        for row_idx, row in enumerate(dataframe_to_rows(report_df, index=False, header=False), start=start_row+1):
            for col_idx, val in enumerate(row, start=1):
                cell = ws.cell(row=row_idx, column=col_idx, value=val)
                cell.font = data_font
                cell.border = thin_border
                
                # Highlight risk categories
                if report_df.columns[col_idx-1] == 'risk_category':
                    val_str = str(val).upper()
                    if val_str == 'CRITICAL':
                        cell.fill = PatternFill(start_color="FCE4D6", end_color="FCE4D6", fill_type="solid") # light red
                        cell.font = Font(name="Arial", size=10, bold=True, color="C00000")
                    elif val_str == 'HIGH':
                        cell.fill = PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid") # light yellow
                        cell.font = Font(name="Arial", size=10, bold=True, color="7F6000")
                    elif val_str == 'MEDIUM':
                        cell.fill = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid") # light green
                        cell.font = Font(name="Arial", size=10, color="375623")
                        
        # Autofit columns
        for col in ws.columns:
            max_len = max(len(str(cell.value or '')) for cell in col)
            col_letter = col[0].column_letter
            ws.column_dimensions[col_letter].width = max(max_len + 3, 12)
            
        wb.save(filepath)
        logger.info(f"Excel report generated at {filepath}")
        return filepath
        
    def generate_pdf(self, df, filename):
        """Generates a styled executive PDF report."""
        filepath = os.path.join(self.reports_dir, filename)
        doc = SimpleDocTemplate(filepath, pagesize=letter, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
        
        styles = getSampleStyleSheet()
        
        # Custom Typography
        title_style = ParagraphStyle(
            name="TitleStyle",
            parent=styles["Heading1"],
            fontSize=22,
            leading=26,
            textColor=colors.HexColor("#1e3a8a"), # Navy
            spaceAfter=6
        )
        subtitle_style = ParagraphStyle(
            name="SubtitleStyle",
            parent=styles["Normal"],
            fontSize=10,
            textColor=colors.HexColor("#64748b"), # Grey
            spaceAfter=20
        )
        heading_style = ParagraphStyle(
            name="HeadingStyle",
            parent=styles["Heading2"],
            fontSize=14,
            leading=18,
            textColor=colors.HexColor("#0f172a"),
            spaceBefore=12,
            spaceAfter=8
        )
        body_style = ParagraphStyle(
            name="BodyStyle",
            parent=styles["BodyText"],
            fontSize=9.5,
            leading=14,
            textColor=colors.HexColor("#334155")
        )
        
        story = []
        
        # 1. Header
        story.append(Paragraph("Financial Fraud Monitoring Report", title_style))
        story.append(Paragraph(f"Enterprise Analytics & Model Predictions | Generated on {datetime.now().strftime('%Y-%m-%d %H:%M')}", subtitle_style))
        story.append(Spacer(1, 10))
        
        # 2. Summary KPIs Block
        total = len(df)
        fraud = df['prediction'].sum() if 'prediction' in df.columns else 0
        fraud_pct = (fraud / total * 100) if total > 0 else 0.0
        avg_risk = df['risk_score'].mean() if 'risk_score' in df.columns else 0.0
        
        kpi_data = [
            [
                Paragraph("<b>Total Audited Transactions</b>", body_style),
                Paragraph("<b>Flagged Fraud Alerts</b>", body_style),
                Paragraph("<b>Alert Rate</b>", body_style),
                Paragraph("<b>Average Risk Index</b>", body_style)
            ],
            [
                Paragraph(f"{total:,}", heading_style),
                Paragraph(f"<font color='red'>{fraud:,}</font>", heading_style),
                Paragraph(f"{fraud_pct:.2f}%", heading_style),
                Paragraph(f"{avg_risk:.2f} / 100", heading_style)
            ]
        ]
        
        kpi_table = Table(kpi_data, colWidths=[1.8*inch, 1.8*inch, 1.8*inch, 1.8*inch])
        kpi_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#f1f5f9")),
            ('ALIGN', (0,0), (-1,-1), 'CENTER'),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
            ('GRID', (0,0), (-1,-1), 1, colors.HexColor("#cbd5e1")),
            ('TOPPADDING', (0,0), (-1,-1), 8),
            ('BOTTOMPADDING', (0,0), (-1,-1), 8),
        ]))
        
        story.append(Paragraph("System Executive Summary:", heading_style))
        story.append(kpi_table)
        story.append(Spacer(1, 15))
        
        # 3. Transaction Listings Table
        story.append(Paragraph("Transaction Prediction Log (Top 15 Most Recent):", heading_style))
        
        # Get subset of columns and limit to 15 rows for display
        display_df = df.copy()
        if len(display_df) > 15:
            display_df = display_df.head(15)
            
        columns_to_keep = ["timestamp", "transaction_id", "customer_id", "transaction_amount", "risk_score", "risk_category", "recommended_action"]
        # Ensure columns exist, fill if missing
        for col in columns_to_keep:
            if col not in display_df.columns:
                display_df[col] = "N/A"
        display_df = display_df[columns_to_keep]
        
        # Add column names mapping
        cols_mapped = ["TIMESTAMP", "TXN ID", "CUST ID", "AMOUNT (INR)", "RISK SCORE", "RISK CAT", "ACTION"]
        
        table_rows = [cols_mapped]
        for idx, row in display_df.iterrows():
            # Format row elements
            cat = str(row['risk_category']).upper()
            act = str(row['recommended_action']).upper()
            
            # Format color based on risk category
            if cat == 'CRITICAL':
                cat_p = f"<font color='red'><b>{cat}</b></font>"
                act_p = f"<font color='red'><b>{act}</b></font>"
            elif cat == 'HIGH':
                cat_p = f"<font color='orange'><b>{cat}</b></font>"
                act_p = f"<font color='orange'><b>{act}</b></font>"
            elif cat == 'MEDIUM':
                cat_p = f"<font color='yellow'><b>{cat}</b></font>"
                act_p = f"<b>{act}</b>"
            else:
                cat_p = f"<font color='green'>{cat}</font>"
                act_p = f"<font color='green'>{act}</font>"
                
            table_rows.append([
                str(row['timestamp']),
                str(row['transaction_id']),
                str(row['customer_id']),
                f"{float(row['transaction_amount']):,.2f}",
                f"{float(row['risk_score']):.2f}",
                Paragraph(cat_p, body_style),
                Paragraph(act_p, body_style)
            ])
            
        table_width = [1.3*inch, 0.8*inch, 0.8*inch, 1.1*inch, 0.9*inch, 0.9*inch, 1.2*inch]
        log_table = Table(table_rows, colWidths=table_width)
        log_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#1e3a8a")),
            ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
            ('ALIGN', (0,0), (-1,-1), 'CENTER'),
            ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#cbd5e1")),
            ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
            ('FONTSIZE', (0,0), (-1,0), 8),
            ('FONTSIZE', (0,1), (-1,-1), 8),
            ('TOPPADDING', (0,0), (-1,-1), 5),
            ('BOTTOMPADDING', (0,0), (-1,-1), 5),
            ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor("#f8fafc")]),
        ]))
        story.append(log_table)
        story.append(Spacer(1, 20))
        
        # 4. Footer disclaimer
        story.append(Paragraph("<b>Disclaimer:</b> This report is generated dynamically by the Financial Fraud Risk Analytics platform using machine learning. Flags are indicative of statistical risk profiles and should be subjected to operational verification.", ParagraphStyle(name="Disclaimer", parent=styles["Normal"], fontSize=7.5, textColor=colors.HexColor("#94a3b8"), leading=10)))
        
        # Build Document
        doc.build(story)
        logger.info(f"PDF report generated at {filepath}")
        return filepath
