import joblib
from loguru import logger
import sys

logger.remove()
logger.add(sys.stdout, format="{time} | {level} | {message}")
logger.add("logs/app.log", rotation="1 MB")

def load_model(path: str):
    try:
        model = joblib.load(path)
        logger.info(f"Model loaded: {path}")
        return model
    except Exception as e:
        logger.error(f"Failed to load model {path}: {e}")
        raise

def get_logger():
    return logger