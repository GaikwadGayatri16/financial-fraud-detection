import os
import logging
import yaml

def setup_logger(name="financial_fraud_logger", log_file="app.log"):
    """
    Sets up a logger with console and file handlers, reading from config.yaml if available.
    """
    config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config", "config.yaml")
    log_level = logging.INFO
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    logs_dir = "logs"
    
    # Try reading from config.yaml
    if os.path.exists(config_path):
        try:
            with open(config_path, "r") as f:
                config = yaml.safe_load(f)
                log_cfg = config.get("logging", {})
                level_str = log_cfg.get("level", "INFO")
                log_level = getattr(logging, level_str.upper(), logging.INFO)
                log_format = log_cfg.get("format", log_format)
                paths_cfg = config.get("paths", {})
                logs_dir = paths_cfg.get("logs_dir", logs_dir)
        except Exception:
            pass # fallback to default if error reading config
            
    # Ensure logs directory exists
    os.makedirs(logs_dir, exist_ok=True)
    
    logger = logging.getLogger(name)
    logger.setLevel(log_level)
    
    # Avoid duplicate handlers if logger already initialized
    if not logger.handlers:
        formatter = logging.Formatter(log_format)
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
        
        # File handler
        file_path = os.path.join(logs_dir, log_file)
        file_handler = logging.FileHandler(file_path, encoding='utf-8')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        
    return logger
