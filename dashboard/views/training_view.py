import streamlit as st
import os
import yaml
import pandas as pd
from training.model_training import ModelTrainer

def render_training_view(df):
    """Renders the Model Training triggering view."""
    st.markdown("<h1 class='page-title'>Model Training & Optimization</h1>", unsafe_allow_html=True)
    st.markdown("<p class='page-subtitle'>Configure dataset balancing algorithms, select parameters, and train the model inventory.</p>", unsafe_allow_html=True)
    
    # Check if a model is already trained
    metadata_path = "saved_models/best_model_metadata.yaml"
    has_model = os.path.exists(metadata_path)
    
    if has_model:
        try:
            with open(metadata_path, "r") as f:
                meta = yaml.safe_load(f)
            st.success(f"ℹ️ Active Model: **{meta.get('best_model_name')}** is trained and active on the platform (Balanced via **{meta.get('sampling_strategy')}**).")
        except Exception:
            pass
            
    st.markdown("### Training Configurations")
    
    col1, col2 = st.columns(2)
    with col1:
        sampling_strategy = st.selectbox(
            "Imbalanced Data Handling Strategy",
            options=["SMOTE", "ADASYN", "Random Oversampling", "Random Undersampling", "Class Weighting", "None"],
            help="Select the resampling technique to balance the fraud class (9.6% baseline) prior to training."
        )
    with col2:
        search_method = st.selectbox(
            "Hyperparameter Optimization Mode",
            options=["GridSearch", "Default Parameters"],
            help="Select GridSearch to tune model parameters using cross-validation, or train models with baseline parameters for speed."
        )
        
    st.markdown("### Model Selection List")
    st.info("The training pipeline executes in parallel across **13 industrial algorithms**: Logistic Regression, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, AdaBoost, XGBoost, LightGBM, CatBoost, Support Vector Machine, KNN, Naive Bayes, and Isolation Forest.")
    
    # Trigger button
    if st.button("🚀 Execute Model Training Pipeline", use_container_width=True):
        st.toast("Model training initialized. Fitting preprocessors...")
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            status_text.text("Preprocessing data and setting up cross-validation splits...")
            progress_bar.progress(15)
            
            # Initialize ModelTrainer
            trainer = ModelTrainer()
            
            status_text.text("Balancing training sets and executing GridSearch across 13 models... (This may take 1-2 minutes)")
            progress_bar.progress(40)
            
            # Run training
            leaderboard_df, trained_models, _, _ = trainer.run_training_pipeline(
                df, 
                sampling_strategy=sampling_strategy,
                search_method=search_method
            )
            
            progress_bar.progress(90)
            status_text.text("Saving artifacts and logging evaluationleaderboards...")
            
            st.balloons()
            st.success(f"🎉 Model Training Pipeline Completed Successfully! Auto-selected best model: **{leaderboard_df.loc[0, 'Model_Name']}** (F1-Score: {leaderboard_df.loc[0, 'F1_Score']:.4f}).")
            
            # Show top models
            st.markdown("#### Top Performing Models Leaderboard")
            st.dataframe(
                leaderboard_df[["Model_Name", "F1_Score", "ROC_AUC", "Accuracy", "Precision", "Recall", "Training_Time_Sec"]].head(5),
                use_container_width=True
            )
            
            progress_bar.progress(100)
            status_text.text("Finished.")
            
        except Exception as e:
            st.error(f"❌ Training Pipeline Error: {str(e)}")
            status_text.text("Failed.")
            progress_bar.empty()
