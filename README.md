# Financial Fraud Detection & Risk Analytics Platform

An enterprise-grade risk monitoring and fraud detection application designed for banking and fintech infrastructures. The platform performs real-time transactional auditing, risk score calculations, machine learning classification comparison, and local/global explainability analysis.

---

## 🏗️ System Architecture & Design Diagrams

### 1. System Architecture Diagram
This diagram shows the modular architecture of the platform, separating ingestion, preprocessing, modeling, database, reporting, and dashboard presentation layers.

```mermaid
graph TD
    subgraph Client Layer
        A[Streamlit Web UI]
    end
    subgraph Application Layer
        B[App Router dashboard/app.py]
        C[Views Controller dashboard/views/*]
    end
    subgraph Service Layer
        D[Data Preprocessor preprocessing/data_preprocessing.py]
        E[Feature Engineering feature_engineering/features.py]
        F[SHAP XAI explainability/shap_explainers.py]
        G[Report Generator reports/report_generator.py]
    end
    subgraph Data & Storage Layer
        H[(SQLite Database database/fraud_predictions.db)]
        I[CSV Datasets data/ & enhanced_data/]
        J[Serialized Models saved_models/*.pkl]
    end

    A <--> B
    B --> C
    C <--> D
    C <--> E
    C <--> F
    C <--> G
    C <--> H
    D --> I
    J --> C
```

### 2. Data Flow Diagram (DFD Level 1)
Shows how transaction telemetry flows from input screens, through preprocessing and model inference, to database synchronization and output reports.

```mermaid
graph LR
    A[Raw/Single Transaction Input] --> B(Data Preprocessor)
    B --> C(Feature Engineering & Risk Scoring)
    C --> D{ML Inference Engine}
    D -->|Fraud Probability| E(Decision Controller)
    E -->|Approve/Review/Block| F[Interactive Dashboard GUI]
    E -->|Write Prediction Log| G[(SQLite Ledger)]
    E -->|Generate Document| H[PDF/Excel/CSV Exporter]
```

### 3. Use Case Diagram
Maps the actions that Risk Analysts and System Administrators can perform on the platform.

```mermaid
graph TD
    subgraph Users
        RA[Risk Analyst]
        SA[System Administrator]
    end
    subgraph Platform Use Cases
        UC1(View Risk Dashboard KPIs)
        UC2(Audit Single Transaction Real-time)
        UC3(Inspect Local SHAP Explanations)
        UC4(Download PDF/Excel Audit Reports)
        UC5(Retrain ML Models Inventory)
        UC6(Adjust Risk Score Scoring Weights)
        UC7(Truncate SQLite Ledger Logs)
    end

    RA --> UC1
    RA --> UC2
    RA --> UC3
    RA --> UC4
    SA --> UC5
    SA --> UC6
    SA --> UC7
```

### 4. Entity-Relationship (ER) Diagram
Defines the SQLite database schema storing prediction logs.

```mermaid
erDiagram
    PREDICTION_HISTORY {
        int id PK
        string timestamp
        string transaction_id
        string customer_id
        float transaction_amount
        string merchant_category
        string payment_method
        string device_type
        string location
        float risk_score
        float fraud_probability
        int prediction
        string risk_category
        string recommended_action
        string model_used
    }
```

### 5. Class Diagram
Illustrates the relationships and signatures of our modular Python components.

```mermaid
classDiagram
    class DataPreprocessor {
        +list categorical_cols
        +list numerical_cols
        +dict scalers
        +dict imputers
        +dict label_encoders
        +fit(df)
        +transform(df)
        +save(filepath)
        +load(filepath)
    }
    class DBManager {
        +string db_path
        +init_db()
        +insert_prediction(...)
        +get_prediction_history() DataFrame
        +clear_history()
    }
    class SHAPExplainerManager {
        +object model
        +DataFrame X_sample
        +object explainer
        +array shap_values
        +initialize_explainer()
        +compute_shap_values(X_eval)
        +get_summary_plot() Figure
        +get_local_waterfall_plot() Figure
        +explain_local_factors() tuple
    }
    class ReportGenerator {
        +string reports_dir
        +generate_csv(df, filename)
        +generate_excel(df, filename)
        +generate_pdf(df, filename)
    }
```

### 6. Sequence Diagram (Real-Time Auditing)
Traces the execution sequence when a Risk Analyst audits a suspicious transaction.

```mermaid
sequenceDiagram
    actor Analyst as Risk Analyst
    participant App as Streamlit Dashboard
    participant Pre as Data Preprocessor
    participant Eng as Feature Engineer
    participant ML as ML Model
    participant DB as SQLite DB
    participant SHAP as SHAP Explainer

    Analyst->>App: Input Transaction Details & Click Audit
    App->>Eng: Compute Derived Risk Scores (Loc, Dev, Merch)
    Eng-->>App: Risk Scores & Category
    App->>Pre: Transform Inputs (Scale & Encode)
    Pre-->>App: Preprocessed Vector
    App->>ML: Predict Probability
    ML-->>App: Fraud Class & Probability
    App->>DB: Write Prediction Logs
    App->>SHAP: Calculate Local Drivers
    SHAP-->>App: Waterfall Chart & Explanations
    App-->>Analyst: Render Risk Cards, SHAP Plots, and Action Banners
```

---

## ⚙️ Installation Guide

### Prerequisites
- Python 3.9, 3.10, or 3.11 installed.
- Git (optional, for cloning).

### Steps
1. **Clone or Extract Project Workspace**
   Open your terminal in the project directory:
   ```bash
   cd "C:\Gayatri\AMDOX\Financial Fraud Detection"
   ```

2. **Create a Virtual Environment (Recommended)**
   ```bash
   python -m venv venv
   # On Windows:
   .\venv\Scripts\activate
   ```

3. **Install Dependencies**
   Install all required libraries including scikit-learn, xgboost, lightgbm, catboost, shap, reportlab, and openpyxl:
   ```bash
   pip install -r requirements.txt
   ```

4. **Enhance Dataset & Pre-train Models**
   Run the scripts to generate the expanded dataset and initialize the model leaderboards:
   ```bash
   # Generate enhanced dataset
   python -m preprocessing.data_enhancement
   # Train the 13 machine learning models
   python -m training.model_training
   ```

5. **Launch the Dashboard**
   ```bash
   streamlit run dashboard/app.py
   ```
   The application will automatically open in your default browser at `http://localhost:8501`.

---

## 📖 User Manual (Navigation Guide)

The platform organizes its 15 analysis views into a clean, 6-page consolidated sidebar layout. Subgroups are structured as interactive, high-fidelity internal tabs:

1.  **🛡️ Executive Dashboard**: Core metrics center displaying live transaction audits, alert queues, risk trends, and systemic threat indices.
2.  **📂 Data Engineering Hub**:
    *   **📊 Raw Explorer**: Grid view of base transaction records with multi-dimensional filtering.
    *   **📈 Enhanced Profile**: Distribution charts of synthetic client, device, and network telemetry.
    *   **🧼 Preprocessing & Cleaning**: IQR outlier checks, unique key logs, and preprocessing pipeline audits.
    *   **🔍 Visual EDA**: Dynamic Plotly visualizations (amounts, channels, payment methods, hourly alerts, heatmaps).
    *   **🔄 Cyclical Encodings**: Visual demonstration of 2D hourly cyclical mappings and domain formula reviews.
3.  **⚙️ Model Arena & Tuning**:
    *   **🚀 Balancing & Training**: UI tools to configure balancing algorithms (SMOTE, ADASYN) and trigger training.
    *   **🏆 Model Leaderboards**: Leaderboard comparison of metrics (F1, AUC, Latency) across 13 algorithms.
    *   **📈 Diagnostic Curves**: Confusion matrices, ROC curves, PR curves, and Calibration curves.
4.  **🔮 Explainable AI (XAI)**:
    *   **Local Prediction Explainer**: Selection slider to run local predictions, mapping risk escalators and XAI waterfall drivers.
    *   **Global Model Interpretability**: Beeswarm and bar plots representing feature importance averages.
5.  **🚀 Live Operations**:
    *   **🔍 Real-Time Audit**: Manual input form to execute live transaction checks and compute instant risk scores.
    *   **🗺️ Geographic Exposure**: Geographic bubble map of fraud clusters mapped on Open Street Map tiles.
    *   **💾 SQLite Audit Logs**: Prediction logs database search, filter, and truncate page.
    *   **🖨️ Analytical Reports**: Compilation forms to download executive PDFs, spreadsheets, and CSV files.
6.  **🔧 System Settings**: Core configuration dashboard to switch active models, adjust probability classification thresholds, and calibrate risk weights.

---

## 📊 Model Comparison Executive Summary

The model inventory was trained on balanced datasets. Below is the operational comparison of the top classification models:

1.  **Ensemble Tree Models (XGBoost, Random Forest, LightGBM, CatBoost)**:
    -   *Performance*: Highest F1-score (~0.99-1.00) and ROC-AUC due to the clear mathematical correlations generated during synthetic data enhancement.
    -   *Latency*: Extremely fast prediction scoring times (<0.005 seconds), making them the optimal choices for high-frequency banking gates.
2.  **Linear Models (Logistic Regression, Support Vector Classifier)**:
    -   *Performance*: High accuracy, but require slightly longer training times on large balanced feature matrices (especially SVC with probability estimation).
3.  **Anomaly Detection (Isolation Forest)**:
    -   *Performance*: Unsupervised approach, achieves solid recall without using label training, useful as a fallback for detecting zero-day fraud variants.

---

## 💡 Business Insights & Strategic Recommendations

Based on exploratory data analysis of the transactional logs:
-   **Late-Night Risks**: Fraud alerts spike significantly between **11:00 PM and 4:00 AM**. Financial institutions should apply strict step-up authentication (MFA challenge) during these hours.
-   **Telemetry Indicators**: The usage of a **VPN or Proxy** combined with a low **Device Trust Score** is the single strongest indicator of account takeover attempts. Blocking transactions originating from unverified VPN endpoints can prevent up to 70% of digital fraud attempts.
-   **Merchant Category Vulnerabilities**: **Travel and Electronics** show the highest average transaction values and represent the highest monetary loss to fraud. Applying velocity limits on these merchant codes is highly recommended.
