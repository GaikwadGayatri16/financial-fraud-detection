import os
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import IsolationForest
from xgboost import XGBClassifier
from utils.logger import setup_logger

# Optional imports for LightGBM and CatBoost
try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

logger = setup_logger("model_wrapper", "model_wrapper.log")

class IsolationForestWrapper:
    """Wrapper for Isolation Forest to mimic a classifier interface."""
    def __init__(self, contamination=0.1, random_state=42):
        self.model = IsolationForest(contamination=contamination, random_state=random_state)
        self.classes_ = np.array([0, 1])
        
    def fit(self, X, y=None):
        self.model.fit(X)
        return self
        
    def predict(self, X):
        # Isolation Forest outputs 1 for inlier (normal) and -1 for anomaly (fraud)
        preds = self.model.predict(X)
        # Map -1 to 1 (fraud) and 1 to 0 (normal)
        return np.where(preds == -1, 1, 0)
        
    def predict_proba(self, X):
        # Lower decision scores mean more anomalous
        scores = -self.model.decision_function(X)
        # Apply sigmoid to convert to a pseudo-probability range [0, 1]
        probs = 1.0 / (1.0 + np.exp(-scores))
        # Return probability matrix [P(normal), P(fraud)]
        return np.vstack([1 - probs, probs]).T

def get_model_registry(random_state=42):
    """
    Returns a registry of all ML model objects and their hyperparameter grids.
    """
    registry = {
        "Logistic Regression": {
            "model": LogisticRegression(max_iter=1000, random_state=random_state),
            "params": {
                "C": [1.0],
                "solver": ["liblinear"]
            }
        },
        "Decision Tree": {
            "model": DecisionTreeClassifier(random_state=random_state),
            "params": {
                "max_depth": [5]
            }
        },
        "Random Forest": {
            "model": RandomForestClassifier(random_state=random_state, n_jobs=-1),
            "params": {
                "n_estimators": [50],
                "max_depth": [5]
            }
        },
        "Extra Trees": {
            "model": ExtraTreesClassifier(random_state=random_state, n_jobs=-1),
            "params": {
                "n_estimators": [50],
                "max_depth": [5]
            }
        },
        "Gradient Boosting": {
            "model": GradientBoostingClassifier(random_state=random_state),
            "params": {
                "n_estimators": [50]
            }
        },
        "AdaBoost": {
            "model": AdaBoostClassifier(random_state=random_state),
            "params": {
                "n_estimators": [50]
            }
        },
        "XGBoost": {
            "model": XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=random_state, n_jobs=-1),
            "params": {
                "n_estimators": [50],
                "max_depth": [3]
            }
        },
        "Support Vector Machine": {
            "model": SVC(probability=True, max_iter=1000, random_state=random_state),
            "params": {
                "C": [1.0],
                "kernel": ["linear"]
            }
        },
        "KNN": {
            "model": KNeighborsClassifier(n_jobs=-1),
            "params": {
                "n_neighbors": [5]
            }
        },
        "Naive Bayes": {
            "model": GaussianNB(),
            "params": {
                "var_smoothing": [1e-9]
            }
        },
        "Isolation Forest": {
            "model": IsolationForestWrapper(random_state=random_state),
            "params": {
                "model__contamination": [0.1]
            }
        }
    }
    
    # Dynamically add LightGBM if installed
    if HAS_LGBM:
        registry["LightGBM"] = {
            "model": LGBMClassifier(random_state=random_state, n_jobs=-1, verbose=-1),
            "params": {
                "n_estimators": [50]
            }
        }
    else:
        logger.warning("LightGBM not installed. Skipping from registry.")
        
    # Dynamically add CatBoost if installed
    if HAS_CATBOOST:
        registry["CatBoost"] = {
            "model": CatBoostClassifier(random_state=random_state, verbose=0),
            "params": {
                "iterations": [50]
            }
        }
    else:
        logger.warning("CatBoost not installed. Skipping from registry.")
        
    return registry

def save_model(model, filepath):
    """Saves a model object to disk."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(model, filepath)
    logger.info(f"Successfully saved model to {filepath}")

def load_model(filepath):
    """Loads a model object from disk."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Model file not found at {filepath}")
    logger.info(f"Successfully loaded model from {filepath}")
    return joblib.load(filepath)
