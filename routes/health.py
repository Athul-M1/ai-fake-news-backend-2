from flask import Blueprint, jsonify
from models.model_manager import ModelManager

health_bp = Blueprint('health', __name__)
model_manager = ModelManager()

@health_bp.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "model_loaded": model_manager.model_trained,
        "endpoints": {
            "POST /analyze": "Analyze news text/URL",
            "POST /retrain": "Retrain model",
            "GET /health": "Health check"
        }
    })

@health_bp.route('/example', methods=['GET'])
def example():
    """Example response format"""
    return jsonify({
        "prediction": "Fake",
        "confidence": 85,
        "credibility": 15,
        "sentiment": "Emotional",
        "sourceQuality": 25
    })