import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    """Application configuration"""
    DEBUG = os.getenv('DEBUG', 'True').lower() == 'true'
    PORT = int(os.getenv('PORT', 5000))
    HOST = os.getenv('HOST', '0.0.0.0')
    
    # Model paths
    MODEL_PATH = os.getenv('MODEL_PATH', 'model.pkl')
    VECTORIZER_PATH = os.getenv('VECTORIZER_PATH', 'vectorizer.pkl')
    
    # Dataset paths
    TRUE_DATA_PATH = os.getenv('TRUE_DATA_PATH', 'data/True.csv')
    FAKE_DATA_PATH = os.getenv('FAKE_DATA_PATH', 'data/Fake.csv')
    
    # Model parameters
    TFIDF_MAX_FEATURES = int(os.getenv('TFIDF_MAX_FEATURES', 3000))
    RF_N_ESTIMATORS = int(os.getenv('RF_N_ESTIMATORS', 100))
    RF_MAX_DEPTH = int(os.getenv('RF_MAX_DEPTH', 15))
    
    # Analysis weights
    ML_WEIGHT = float(os.getenv('ML_WEIGHT', 0.6))
    RULE_WEIGHT = float(os.getenv('RULE_WEIGHT', 0.4))
    
    # Thresholds (read from environment variables)
    FAKE_THRESHOLD = float(os.getenv('FAKE_THRESHOLD', 0.65))
    REAL_THRESHOLD = float(os.getenv('REAL_THRESHOLD', 0.35))
    
    # Domain lists
    RELIABLE_DOMAINS = [
        'reuters.com', 'apnews.com', 'bbc.com', 'nytimes.com',
        'theguardian.com', 'washingtonpost.com', 'wsj.com',
        'npr.org', 'ap.org', 'bloomberg.com'
    ]
    
    UNRELIABLE_DOMAINS = [
        'infowars.com', 'naturalnews.com', 'beforeitsnews.com',
        'worldtruth.tv', 'humansarefree.com', 'yournewswire.com'
    ]

config = Config()