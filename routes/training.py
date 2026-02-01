from flask import Blueprint, jsonify
from models.model_manager import ModelManager

training_bp = Blueprint('training', __name__)
model_manager = ModelManager()

@training_bp.route('/retrain', methods=['POST'])
def retrain():
    """Retrain model with current datasets"""
    try:
        success = model_manager.train_model()
        
        if success:
            return jsonify({
                "status": "success",
                "message": "Model retrained successfully",
                "model_trained": model_manager.model_trained
            })
        else:
            return jsonify({
                "status": "error",
                "message": "Failed to retrain model"
            }), 500
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500