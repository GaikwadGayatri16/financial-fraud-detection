import os
import matplotlib
matplotlib.use('Agg') # Non-interactive backend to prevent UI thread issues in server
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from utils.logger import setup_logger

logger = setup_logger("shap_explainers", "shap_explainers.log")

class SHAPExplainerManager:
    def __init__(self, model, X_sample):
        """
        Initializes the SHAP Explainer with a model and reference sample dataset.
        X_sample should be a preprocessed pandas DataFrame.
        """
        self.model = model
        self.X_sample = X_sample
        self.explainer = None
        self.shap_values = None
        self.initialize_explainer()
        
    def initialize_explainer(self):
        """Selects and fits the correct SHAP explainer."""
        logger.info("Initializing SHAP explainer...")
        try:
            # Check model type to use specialized explainers
            model_class = self.model.__class__.__name__
            
            # Tree models
            if model_class in ["RandomForestClassifier", "ExtraTreesClassifier", "GradientBoostingClassifier", "LGBMClassifier", "XGBClassifier", "CatBoostClassifier"]:
                self.explainer = shap.TreeExplainer(self.model)
            # Linear models
            elif model_class in ["LogisticRegression", "LinearSVC"]:
                self.explainer = shap.LinearExplainer(self.model, self.X_sample)
            # Default fallback (KernelExplainer or basic Explainer)
            else:
                # Use a small background dataset for KernelExplainer to speed it up
                background = shap.kmeans(self.X_sample, 5) if len(self.X_sample) > 5 else self.X_sample
                # For basic classifier, we wrap the predict_proba method
                if hasattr(self.model, "predict_proba"):
                    self.explainer = shap.KernelExplainer(self.model.predict_proba, background)
                else:
                    self.explainer = shap.KernelExplainer(self.model.predict, background)
                    
            logger.info(f"SHAP Explainer initialized successfully using {self.explainer.__class__.__name__}")
        except Exception as e:
            logger.error(f"Error initializing SHAP explainer: {str(e)}", exc_info=True)
            
    def compute_shap_values(self, X_eval):
        """Computes SHAP values for the evaluation dataset."""
        if self.explainer is None:
            logger.warning("Explainer is not initialized. Cannot compute SHAP values.")
            return None
            
        logger.info(f"Computing SHAP values for {len(X_eval)} samples...")
        try:
            # Handle different output structures of TreeExplainer vs KernelExplainer
            model_class = self.model.__class__.__name__
            
            if model_class in ["RandomForestClassifier", "ExtraTreesClassifier", "LGBMClassifier"] or "KernelExplainer" in self.explainer.__class__.__name__:
                # For classification models, SHAP values are returned as a list of arrays (one per class)
                # Class 1 is fraud
                raw_values = self.explainer.shap_values(X_eval)
                if isinstance(raw_values, list):
                    self.shap_values = raw_values[1] # pick class 1 (Fraudulent)
                elif isinstance(raw_values, np.ndarray) and len(raw_values.shape) == 3:
                    self.shap_values = raw_values[:, :, 1]
                else:
                    self.shap_values = raw_values
            else:
                # TreeExplainer for XGBoost/CatBoost/GradientBoosting returns values directly for the output
                self.shap_values = self.explainer.shap_values(X_eval)
                if isinstance(self.shap_values, list) and len(self.shap_values) > 1:
                    self.shap_values = self.shap_values[1]
                    
            logger.info("SHAP values computed successfully.")
            return self.shap_values
        except Exception as e:
            logger.error(f"Error computing SHAP values: {str(e)}", exc_info=True)
            return None
            
    def get_summary_plot(self, X_eval):
        """Generates global SHAP summary beeswarm plot."""
        if self.shap_values is None:
            self.compute_shap_values(X_eval)
            
        plt.clf()
        fig = plt.figure(figsize=(10, 6))
        # Clear current axes
        ax = fig.gca()
        shap.summary_plot(self.shap_values, X_eval, show=False, plot_size=None)
        plt.tight_layout()
        return fig
        
    def get_bar_plot(self, X_eval):
        """Generates global feature importance bar plot using SHAP."""
        if self.shap_values is None:
            self.compute_shap_values(X_eval)
            
        plt.clf()
        fig = plt.figure(figsize=(10, 6))
        shap.summary_plot(self.shap_values, X_eval, plot_type="bar", show=False, plot_size=None)
        plt.tight_layout()
        return fig
        
    def get_local_waterfall_plot(self, single_row_df, prediction_prob):
        """Generates local waterfall plot for a single transaction prediction."""
        if self.explainer is None:
            return None
            
        plt.clf()
        fig = plt.figure(figsize=(10, 5))
        
        # Recalculate SHAP values for single row
        # Ensure explainer is fit
        try:
            model_class = self.model.__class__.__name__
            if "KernelExplainer" in self.explainer.__class__.__name__:
                raw_shap = self.explainer.shap_values(single_row_df)
                if isinstance(raw_shap, list):
                    row_shap = raw_shap[1][0]
                else:
                    row_shap = raw_shap[0]
                base_value = self.explainer.expected_value[1] if isinstance(self.explainer.expected_value, (list, np.ndarray)) else self.explainer.expected_value
            else:
                raw_shap = self.explainer(single_row_df)
                if hasattr(raw_shap, "values"):
                    # Check if output is list
                    if len(raw_shap.values.shape) == 3: # (samples, features, classes)
                        row_shap = raw_shap.values[0, :, 1]
                        base_value = raw_shap.base_values[0, 1]
                    else:
                        row_shap = raw_shap.values[0]
                        base_value = raw_shap.base_values[0]
                else:
                    row_shap = self.explainer.shap_values(single_row_df)
                    if isinstance(row_shap, list):
                        row_shap = row_shap[1][0]
                    else:
                        row_shap = row_shap[0]
                    base_value = self.explainer.expected_value
                    if isinstance(base_value, (list, np.ndarray)):
                        base_value = base_value[1]
                        
            # Create Explanation object for plotting
            exp = shap.Explanation(
                values=row_shap,
                base_values=base_value,
                data=single_row_df.iloc[0].values,
                feature_names=single_row_df.columns.tolist()
            )
            shap.plots.waterfall(exp, show=False, max_display=10)
            plt.tight_layout()
            return fig
        except Exception as e:
            logger.error(f"Error creating local waterfall plot: {str(e)}", exc_info=True)
            return None

    def get_local_force_plot(self, single_row_df):
        """Generates local force plot (matplotlib format) for single prediction."""
        if self.explainer is None:
            return None
        try:
            plt.clf()
            
            # Retrieve single row shap values
            model_class = self.model.__class__.__name__
            if "KernelExplainer" in self.explainer.__class__.__name__:
                raw_shap = self.explainer.shap_values(single_row_df)
                row_shap = raw_shap[1][0] if isinstance(raw_shap, list) else raw_shap[0]
                base_val = self.explainer.expected_value[1] if isinstance(self.explainer.expected_value, (list, np.ndarray)) else self.explainer.expected_value
            else:
                raw_shap = self.explainer.shap_values(single_row_df)
                if isinstance(raw_shap, list):
                    row_shap = raw_shap[1][0]
                    base_val = self.explainer.expected_value[1]
                else:
                    row_shap = raw_shap[0]
                    base_val = self.explainer.expected_value
                    if isinstance(base_val, (list, np.ndarray)):
                        base_val = base_val[1]
            
            # Generate matplotlib force plot
            fig = shap.force_plot(
                base_val, 
                row_shap, 
                single_row_df.iloc[0], 
                matplotlib=True, 
                show=False
            )
            plt.tight_layout()
            return plt.gcf()
        except Exception as e:
            logger.error(f"Error creating local force plot: {str(e)}", exc_info=True)
            return None

    def get_local_decision_plot(self, single_row_df):
        """Generates local decision plot for single prediction."""
        if self.explainer is None:
            return None
        try:
            plt.clf()
            fig = plt.figure(figsize=(10, 5))
            
            model_class = self.model.__class__.__name__
            if "KernelExplainer" in self.explainer.__class__.__name__:
                raw_shap = self.explainer.shap_values(single_row_df)
                row_shap = raw_shap[1][0] if isinstance(raw_shap, list) else raw_shap[0]
                base_val = self.explainer.expected_value[1] if isinstance(self.explainer.expected_value, (list, np.ndarray)) else self.explainer.expected_value
            else:
                raw_shap = self.explainer.shap_values(single_row_df)
                if isinstance(raw_shap, list):
                    row_shap = raw_shap[1][0]
                    base_val = self.explainer.expected_value[1]
                else:
                    row_shap = raw_shap[0]
                    base_val = self.explainer.expected_value
                    if isinstance(base_val, (list, np.ndarray)):
                        base_val = base_val[1]
                        
            shap.decision_plot(
                base_val, 
                row_shap, 
                single_row_df.columns.tolist(), 
                show=False
            )
            plt.tight_layout()
            return fig
        except Exception as e:
            logger.error(f"Error creating decision plot: {str(e)}", exc_info=True)
            return None

    def explain_local_factors(self, single_row_df, top_n=5):
        """
        Identifies the top N positive and negative risk factors contributing to the prediction.
        Returns two lists of tuples: (feature_name, shap_value, actual_value).
        """
        if self.explainer is None:
            return [], []
            
        try:
            # Retrieve single row shap values
            model_class = self.model.__class__.__name__
            if "KernelExplainer" in self.explainer.__class__.__name__:
                raw_shap = self.explainer.shap_values(single_row_df)
                row_shap = raw_shap[1][0] if isinstance(raw_shap, list) else raw_shap[0]
            else:
                raw_shap = self.explainer.shap_values(single_row_df)
                if isinstance(raw_shap, list):
                    row_shap = raw_shap[1][0]
                else:
                    row_shap = raw_shap[0]
            
            features = single_row_df.columns.tolist()
            actuals = single_row_df.iloc[0].values
            
            # Combine into list of dicts
            factors = []
            for feat, val, act in zip(features, row_shap, actuals):
                factors.append({
                    "feature": feat,
                    "shap_val": val,
                    "actual_val": act
                })
                
            # Sort by SHAP value
            sorted_factors = sorted(factors, key=lambda x: x["shap_val"], reverse=True)
            
            # Top positive drivers (increase fraud probability)
            pos_drivers = [f for f in sorted_factors if f["shap_val"] > 0][:top_n]
            # Top negative drivers (decrease fraud probability / normal indicators)
            neg_drivers = [f for f in reversed(sorted_factors) if f["shap_val"] < 0][:top_n]
            
            return pos_drivers, neg_drivers
        except Exception as e:
            logger.error(f"Error explaining local factors: {str(e)}", exc_info=True)
            return [], []
