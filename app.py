from flask import Flask
from flask_cors import CORS
from config.settings import config
from models.model_manager import ModelManager
from routes.analysis import analysis_bp
from routes.training import training_bp
from routes.health import health_bp

def create_app():
    """Application factory"""
    app = Flask(__name__)
    CORS(app)
    
    # Register blueprints
    app.register_blueprint(analysis_bp)
    app.register_blueprint(training_bp)
    app.register_blueprint(health_bp)
    
    return app

def initialize_model():
    """Initialize ML model"""
    model_manager = ModelManager()
    if not model_manager.load_saved_model():
        print("🔄 Training new model from datasets...")
        model_manager.train_model()
    return model_manager.model_trained

def print_startup_banner(model_status: bool):
    """Print startup banner"""
    print("\n" + "="*60)
    print("FAKE NEWS ANALYZER BACKEND ")
    print("="*60)
    print(f"📊 Model Status: {'✅ TRAINED' if model_status else '❌ NOT TRAINED'}")
    print(f"🌐 Server: http://localhost:{config.PORT}")
    print("\n📬 ENDPOINTS:")
    print("  POST /analyze  - Analyze news (main endpoint)")
    print("  POST /retrain  - Retrain model")
    print("  GET  /health   - Health check")
    print("  GET  /example  - Example response")
    print("\n📤 RESPONSE FORMAT:")
    print("  {")
    print('    "prediction": "Fake/Real/Unclear",')
    print('    "confidence": 0-100,')
    print('    "credibility": 0-100,')
    print('    "sentiment": "Emotional/Positive/Negative/Neutral",')
    print('    "sourceQuality": 0-100')
    print("  }")
    print("="*60 + "\n")

if __name__ == '__main__':
    # Initialize
    app = create_app()
    model_status = initialize_model()
    
    # Print banner
    print_startup_banner(model_status)
    
    # Run app
    app.run(
        debug=config.DEBUG,
        host=config.HOST,
        port=config.PORT
    )