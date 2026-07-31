import os
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, RobustScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from utils.logger import setup_logger

logger = setup_logger("data_preprocessing", "data_preprocessing.log")

class DataPreprocessor:
    def __init__(self, scaler_type="robust"):
        self.scaler_type = scaler_type
        self.scalers = {}
        self.imputers = {}
        self.label_encoders = {}
        self.categorical_cols = [
            "Gender", "Occupation", "Employment_Status", "Customer_Segment",
            "Customer_Risk_Profile", "Loyalty_Level", "Transaction_Type",
            "Transaction_Channel", "Device_Type", "Operating_System", "Browser",
            "State", "Merchant_Category", "Payment_Method", "Card_Type",
            "Merchant_Risk_Level"
        ]
        self.numerical_cols = []
        self.feature_cols = []
        self.is_fitted = False
        
    def detect_outliers_iqr(self, df, column, threshold=3.0):
        """Flag outliers using the Interquartile Range (IQR) method."""
        if column not in df.columns:
            return pd.Series([False] * len(df))
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - threshold * IQR
        upper_bound = Q3 + threshold * IQR
        return (df[column] < lower_bound) | (df[column] > upper_bound)
        
    def fit(self, df):
        """Fits imputers, encoders, and scalers on the training dataframe."""
        logger.info("Fitting DataPreprocessor...")
        
        # Determine numerical columns by excluding ID, Date, targets, and categoricals
        exclude_cols = [
            "Transaction_ID", "Customer_ID", "Transaction_Date", 
            "Fraudulent", "Overall_Risk_Score", "Risk_Category", 
            "Fraud_Probability", "Fraud_Score", "Merchant_ID", 
            "Merchant_Name", "Country", "Home_Country", "Transaction_Country", 
            "Location", "City", "State" # Location columns not needed except State
        ]
        
        # Identify columns
        all_cols = df.columns.tolist()
        self.numerical_cols = [
            c for c in all_cols 
            if c not in self.categorical_cols and c not in exclude_cols 
            and pd.api.types.is_numeric_dtype(df[c])
        ]
        
        logger.info(f"Identified {len(self.numerical_cols)} numerical features.")
        logger.info(f"Identified {len(self.categorical_cols)} categorical features.")
        
        # Fit numerical imputers and scalers
        for col in self.numerical_cols:
            imputer = SimpleImputer(strategy="median")
            imputed_values = imputer.fit_transform(df[[col]])
            self.imputers[col] = imputer
            
            if self.scaler_type == "standard":
                scaler = StandardScaler()
            else:
                scaler = RobustScaler()
            scaler.fit(imputed_values)
            self.scalers[col] = scaler
            
        # Fit categorical encoders and imputers
        for col in self.categorical_cols:
            if col in df.columns:
                # Impute categoricals with most frequent
                imputer = SimpleImputer(strategy="most_frequent")
                imputed_values = imputer.fit_transform(df[[col]].astype(str))
                self.imputers[col] = imputer
                
                # Label encoding
                le = LabelEncoder()
                # Add 'Unknown' class to handle unseen categories at prediction time
                unique_vals = list(np.unique(imputed_values)) + ["Unknown"]
                le.fit(unique_vals)
                self.label_encoders[col] = le
                
        self.feature_cols = self.numerical_cols + self.categorical_cols
        self.is_fitted = True
        logger.info("DataPreprocessor successfully fitted.")
        return self
        
    def transform(self, df):
        """Transforms a dataframe using the fitted preprocessing pipelines."""
        if not self.is_fitted:
            raise ValueError("DataPreprocessor must be fitted before calling transform.")
            
        transformed_df = df.copy()
        
        # Handle duplicates in input if training mode (avoid doing this for single predictions)
        if len(transformed_df) > 1 and "Transaction_ID" in transformed_df.columns:
            transformed_df = transformed_df.drop_duplicates(subset=["Transaction_ID"], keep="first")
            
        # 1. Preprocess Numerical Columns
        for col in self.numerical_cols:
            if col in transformed_df.columns:
                # Impute
                val = transformed_df[[col]]
                val_imputed = self.imputers[col].transform(val)
                # Scale
                transformed_df[col] = self.scalers[col].transform(val_imputed)
            else:
                # If column is missing during real-time prediction, fill with 0
                transformed_df[col] = 0.0
                
        # 2. Preprocess Categorical Columns
        for col in self.categorical_cols:
            if col in transformed_df.columns:
                # Impute
                val = transformed_df[[col]].astype(str)
                val_imputed = self.imputers[col].transform(val).ravel()
                
                # Label Encode
                le = self.label_encoders[col]
                # Map unseen classes to 'Unknown'
                val_mapped = [v if v in le.classes_ else "Unknown" for v in val_imputed]
                transformed_df[col] = le.transform(val_mapped)
            else:
                # Fallback for missing categorical
                le = self.label_encoders[col]
                transformed_df[col] = le.transform(["Unknown"])[0]
                
        # Keep only the feature columns and target if present
        keep_cols = self.feature_cols.copy()
        if "Fraudulent" in df.columns:
            keep_cols.append("Fraudulent")
            
        return transformed_df[keep_cols]
        
    def save(self, file_path):
        """Serializes the fitted preprocessor objects."""
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        joblib.dump(self, file_path)
        logger.info(f"Saved preprocessor state to {file_path}")
        
    @staticmethod
    def load(file_path):
        """Deserializes a fitted preprocessor object."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"No preprocessor file found at {file_path}")
        logger.info(f"Loaded preprocessor state from {file_path}")
        return joblib.load(file_path)

if __name__ == "__main__":
    # Test script
    import pandas as pd
    df = pd.read_csv("enhanced_data/enhanced_financial_fraud_dataset.csv")
    preprocessor = DataPreprocessor()
    preprocessor.fit(df)
    train_processed = preprocessor.transform(df)
    print("Processed Shape:", train_processed.shape)
    print("Features:", preprocessor.feature_cols)
