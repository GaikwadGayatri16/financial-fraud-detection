import os
import sqlite3
import pandas as pd
from datetime import datetime
import yaml
from utils.logger import setup_logger

logger = setup_logger("db_manager", "db_manager.log")

class DBManager:
    def __init__(self, config_path="config/config.yaml"):
        self.config_path = config_path
        self.db_path = "database/fraud_predictions.db"
        self.load_config()
        self.init_db()
        
    def load_config(self):
        if os.path.exists(self.config_path):
            with open(self.config_path, "r") as f:
                config = yaml.safe_load(f)
                paths = config.get("paths", {})
                self.db_path = paths.get("db_path", self.db_path)
                
    def init_db(self):
        """Creates the database and necessary tables if they do not exist."""
        # Ensure database directory exists
        db_dir = os.path.dirname(self.db_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)
            
        logger.info(f"Initializing SQLite database at {self.db_path}")
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Table for storing transaction prediction history
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                transaction_id TEXT,
                customer_id TEXT,
                transaction_amount REAL,
                merchant_category TEXT,
                payment_method TEXT,
                device_type TEXT,
                location TEXT,
                risk_score REAL,
                fraud_probability REAL,
                prediction INTEGER,
                risk_category TEXT,
                recommended_action TEXT,
                model_used TEXT
            )
        """)
        conn.commit()
        conn.close()
        
    def insert_prediction(self, transaction_id, customer_id, amount, merchant_category, 
                          payment_method, device_type, location, risk_score, 
                          fraud_probability, prediction, risk_category, 
                          recommended_action, model_used):
        """Inserts a new prediction record into the database."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        logger.info(f"Inserting prediction for Txn {transaction_id} into database.")
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO prediction_history (
                timestamp, transaction_id, customer_id, transaction_amount, 
                merchant_category, payment_method, device_type, location, 
                risk_score, fraud_probability, prediction, risk_category, 
                recommended_action, model_used
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            timestamp, transaction_id, customer_id, float(amount), 
            merchant_category, payment_method, device_type, location, 
            float(risk_score), float(fraud_probability), int(prediction), 
            risk_category, recommended_action, model_used
        ))
        conn.commit()
        conn.close()
        
    def get_prediction_history(self):
        """Retrieves all predictions from the database as a Pandas DataFrame."""
        logger.info("Retrieving prediction history from database.")
        conn = sqlite3.connect(self.db_path)
        query = "SELECT * FROM prediction_history ORDER BY id DESC"
        df = pd.read_sql_query(query, conn)
        conn.close()
        return df
        
    def clear_history(self):
        """Clears all records in the database."""
        logger.warning("Clearing all prediction history from database.")
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("DELETE FROM prediction_history")
        conn.commit()
        conn.close()

if __name__ == "__main__":
    db = DBManager()
    db.insert_prediction("T1", "C1", 120.5, "Travel", "PayPal", "Mobile", "Delhi", 85.5, 0.85, 1, "High", "Review", "Random Forest")
    history = db.get_prediction_history()
    print("History Shape:", history.shape)
