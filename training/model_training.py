import os
import time
import yaml
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE, ADASYN, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from models.model_wrapper import get_model_registry, save_model
from preprocessing.data_preprocessing import DataPreprocessor
from evaluation.metrics import calculate_all_metrics
from utils.logger import setup_logger

logger = setup_logger("model_training", "model_training.log")

class ModelTrainer:
    def __init__(self, config_path="config/config.yaml"):
        self.config_path = config_path
        self.config = {}
        self.load_config()
        self.random_state = self.config.get("random_state", 42)
        
    def load_config(self):
        if os.path.exists(self.config_path):
            with open(self.config_path, "r") as f:
                self.config = yaml.safe_load(f)
                
    def handle_imbalance(self, X_train, y_train, strategy):
        """
        Applies imbalanced data handling methods based on selected strategy.
        """
        logger.info(f"Applying imbalanced handling strategy: {strategy}")
        if strategy == "SMOTE":
            sampler = SMOTE(random_state=self.random_state)
            X_res, y_res = sampler.fit_resample(X_train, y_train)
        elif strategy == "ADASYN":
            sampler = ADASYN(random_state=self.random_state)
            X_res, y_res = sampler.fit_resample(X_train, y_train)
        elif strategy == "Random Oversampling":
            sampler = RandomOverSampler(random_state=self.random_state)
            X_res, y_res = sampler.fit_resample(X_train, y_train)
        elif strategy == "Random Undersampling":
            sampler = RandomUnderSampler(random_state=self.random_state)
            X_res, y_res = sampler.fit_resample(X_train, y_train)
        elif strategy == "Class Weighting":
            # Just return original data; weighting is handled inside model initializers
            logger.info("Class Weighting requested; data remains unchanged. Model parameters will adjust weight.")
            X_res, y_res = X_train, y_train
        else:
            logger.info("No imbalanced sampling applied.")
            X_res, y_res = X_train, y_train
            
        logger.info(f"Shape after imbalanced handling: X_train={X_res.shape}, y_train={y_res.shape}")
        return X_res, y_res

    def run_training_pipeline(self, df_enhanced, sampling_strategy="SMOTE", search_method="GridSearch"):
        """
        Runs the full preprocessing, splitting, balancing, CV training, hyperparameter tuning,
        and evaluation for all models. Selects and saves the best model.
        """
        logger.info("Starting model training pipeline...")
        
        # 1. Preprocessing
        preprocessor = DataPreprocessor(scaler_type="robust")
        preprocessor.fit(df_enhanced)
        df_processed = preprocessor.transform(df_enhanced)
        
        # Split features and target
        X = df_processed.drop(columns=["Fraudulent"])
        y = df_processed["Fraudulent"]
        
        # Save preprocessor
        saved_models_dir = self.config.get("paths", {}).get("saved_models_dir", "saved_models")
        preprocessor_path = os.path.join(saved_models_dir, "preprocessor.pkl")
        preprocessor.save(preprocessor_path)
        
        # 2. Train-Test Split (Stratified to maintain class distributions)
        test_size = self.config.get("models", {}).get("test_size", 0.2)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=self.random_state
        )
        
        # Save X_test and y_test to disk for dynamic evaluation in the dashboard
        import joblib
        os.makedirs(saved_models_dir, exist_ok=True)
        joblib.dump(X_test, os.path.join(saved_models_dir, "X_test.pkl"))
        joblib.dump(y_test, os.path.join(saved_models_dir, "y_test.pkl"))
        
        # 3. Imbalance Handling
        X_train_res, y_train_res = self.handle_imbalance(X_train, y_train, sampling_strategy)
        
        # Get registry of 13 models
        registry = get_model_registry(random_state=self.random_state)
        
        leaderboard = []
        trained_models = {}
        
        # Determine CV splits
        cv_splits = self.config.get("models", {}).get("cv_splits", 3)
        cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=self.random_state)
        
        logger.info(f"Training models with {cv_splits}-fold Stratified CV...")
        
        for name, spec in registry.items():
            try:
                logger.info(f"--- Training Model: {name} ---")
                model_obj = spec["model"]
                param_grid = spec["params"]
                
                # Apply Class Weighting parameters if applicable
                if sampling_strategy == "Class Weighting" and name not in ["KNN", "Naive Bayes", "Isolation Forest"]:
                    # Inject class_weight parameter dynamically
                    if hasattr(model_obj, 'class_weight'):
                        model_obj.class_weight = 'balanced'
                    elif name == "XGBoost":
                        # scale_pos_weight = negative count / positive count
                        ratio = (y_train == 0).sum() / (y_train == 1).sum()
                        model_obj.scale_pos_weight = ratio
                
                t_start = time.time()
                
                # Perform tuning or fit directly
                if param_grid and len(param_grid) > 0 and name != "Isolation Forest":
                    # Grid Search
                    grid_search = GridSearchCV(
                        estimator=model_obj,
                        param_grid=param_grid,
                        cv=cv,
                        scoring='f1',
                        n_jobs=-1
                    )
                    grid_search.fit(X_train_res, y_train_res)
                    best_model = grid_search.best_estimator_
                    best_params = grid_search.best_params_
                else:
                    # No grid or Isolation Forest
                    best_model = model_obj.fit(X_train_res, y_train_res)
                    best_params = {}
                    
                fit_time = time.time() - t_start
                
                # Evaluate model
                t_predict = time.time()
                y_pred = best_model.predict(X_test)
                pred_time = time.time() - t_predict
                
                # Check for probability prediction support
                if hasattr(best_model, "predict_proba"):
                    y_prob = best_model.predict_proba(X_test)[:, 1]
                else:
                    # fallback if SVM decision function
                    if hasattr(best_model, "decision_function"):
                        scores = best_model.decision_function(X_test)
                        y_prob = 1.0 / (1.0 + np.exp(-scores))
                    else:
                        y_prob = y_pred.astype(float)
                        
                # Compute comprehensive metrics
                metrics = calculate_all_metrics(y_test, y_pred, y_prob, fit_time, pred_time)
                metrics["Model_Name"] = name
                metrics["Best_Params"] = str(best_params)
                
                leaderboard.append(metrics)
                trained_models[name] = best_model
                
                # Save model to disk
                model_name_safe = name.replace(" ", "_").lower()
                save_model(best_model, os.path.join(saved_models_dir, f"model_{model_name_safe}.pkl"))
                
                logger.info(f"Model {name} trained. Test F1={metrics['F1_Score']:.4f}, ROC-AUC={metrics['ROC_AUC']:.4f}")
                
            except Exception as e:
                logger.error(f"Error training {name}: {str(e)}", exc_info=True)
                
        # Create leaderboard dataframe
        leaderboard_df = pd.DataFrame(leaderboard)
        # Sort leaderboard: prioritizing F1 score and ROC-AUC
        leaderboard_df = leaderboard_df.sort_values(by=["F1_Score", "ROC_AUC"], ascending=False).reset_index(drop=True)
        
        # Save leader board to saved_models dir
        leaderboard_path = os.path.join(saved_models_dir, "leaderboard.csv")
        os.makedirs(saved_models_dir, exist_ok=True)
        leaderboard_df.to_csv(leaderboard_path, index=False)
        
        # Identify best model
        if len(leaderboard_df) > 0:
            best_model_name = leaderboard_df.loc[0, "Model_Name"]
            logger.info(f"Auto-selected BEST model: {best_model_name}")
            best_model_obj = trained_models[best_model_name]
            
            # Save best model to disk
            best_model_path = os.path.join(saved_models_dir, "best_model.pkl")
            save_model(best_model_obj, best_model_path)
            
            # Save metadata about best model
            metadata = {
                "best_model_name": best_model_name,
                "sampling_strategy": sampling_strategy,
                "metrics": leaderboard_df.loc[0].to_dict()
            }
            with open(os.path.join(saved_models_dir, "best_model_metadata.yaml"), "w") as f:
                yaml.dump(metadata, f)
        else:
            best_model_name = None
            
        # Return results
        return leaderboard_df, trained_models, X_test, y_test

if __name__ == "__main__":
    # Test script
    df = pd.read_csv("enhanced_data/enhanced_financial_fraud_dataset.csv")
    trainer = ModelTrainer()
    lb, models, Xt, yt = trainer.run_training_pipeline(df, sampling_strategy="SMOTE")
    print(lb[["Model_Name", "F1_Score", "ROC_AUC", "Training_Time_Sec"]].to_string())
