import re
from flask import Blueprint, request, jsonify
from models.detector import FakeNewsDetector
from models.model_manager import ModelManager
from services.sentiment_analyzer import SentimentAnalyzer
from services.source_analyzer import SourceAnalyzer
from config.settings import config

analysis_bp = Blueprint('analysis', __name__)

# Initialize components
detector = FakeNewsDetector()
model_manager = ModelManager()
sentiment_analyzer = SentimentAnalyzer()
source_analyzer = SourceAnalyzer()

# Try to load model on startup
model_manager.load_saved_model()

@analysis_bp.route('/analyze', methods=['POST'])
def analyze():
    """Main analysis endpoint"""
    try:
        data = request.json
        
        # Validate input
        text = data.get('text', '').strip()
        url = data.get('url', '').strip()
        
        if not text:
            return _error_response("No text provided"), 400
        
        # Check for gibberish/nonsensical text
        if _is_gibberish(text):
            return jsonify({
                "prediction": "Unclear",
                "confidence": 50,
                "credibility": 0,
                "sentiment": "Neutral",
                "sourceQuality": source_analyzer.analyze(url),
                "error": "Text appears to be gibberish or nonsensical"
            })
        
        # Get ML prediction
        ml_fake_prob = model_manager.predict(text)
        
        # Get rule-based score
        features = detector.extract_text_features(text)
        rule_fake_prob = detector.calculate_rule_score(features) / 100
        
        # Combine predictions
        if model_manager.model_trained:
            final_fake_prob = (ml_fake_prob * config.ML_WEIGHT + 
                              rule_fake_prob * config.RULE_WEIGHT)
        else:
            final_fake_prob = rule_fake_prob
        
        # Determine final prediction
        prediction, confidence = _determine_prediction(final_fake_prob)
        
        # Calculate credibility
        credibility = int((1 - final_fake_prob) * 100)
        
        # Get sentiment
        sentiment = sentiment_analyzer.analyze(text)
        
        # Get source quality
        source_quality = source_analyzer.analyze(url)
        
        # Build response
        response = {
            "prediction": prediction,
            "confidence": confidence,
            "credibility": credibility,
            "sentiment": sentiment,
            "sourceQuality": source_quality
        }
        
        # Add debug info in development
        if config.DEBUG:
            response["_debug"] = {
                "ml_fake_prob": round(ml_fake_prob * 100, 1),
                "rule_fake_prob": round(rule_fake_prob * 100, 1),
                "final_fake_prob": round(final_fake_prob * 100, 1),
                "features": features
            }
        
        return jsonify(response)
        
    except Exception as e:
        return _error_response(str(e)), 500

def _determine_prediction(fake_prob: float):
    """Determine prediction and confidence from fake probability"""
    
    # More sensitive detection - if > 0.5, it's more likely fake
    if fake_prob >= config.FAKE_THRESHOLD:
        prediction = "Fake"
        confidence = int(fake_prob * 100)
    elif fake_prob <= config.REAL_THRESHOLD:
        prediction = "Real"
        confidence = int((1 - fake_prob) * 100)
    else:
        # In the middle zone, lean towards the higher probability
        if fake_prob > 0.5:
            prediction = "Fake"
            confidence = int(fake_prob * 100)
        else:
            prediction = "Real"
            confidence = int((1 - fake_prob) * 100)
    
    # Ensure confidence is between 1-99
    confidence = max(1, min(99, confidence))
    return prediction, confidence

def _is_gibberish(text: str) -> bool:
    """Detect if text is gibberish/nonsensical"""
    if not text or len(text.strip()) < 3:
        return False
    
    text_lower = text.lower()
    words = text.split()
    
    # Calculate alphanumeric ratio (used in multiple checks)
    alphanumeric_chars = sum(1 for c in text if c.isalnum())
    total_chars = len(text.replace(' ', ''))
    alphanumeric_ratio = alphanumeric_chars / total_chars if total_chars > 0 else 1.0
    
    # Check 1: Very high ratio of numbers and special characters
    # If less than 60% alphanumeric, likely gibberish
    if alphanumeric_ratio < 0.6:
        return True
    
    # Check 2: Very long words without spaces (like "78ewjfs89hvlhkjdsfdssafds")
    if words:
        avg_word_length = sum(len(word) for word in words) / len(words)
        max_word_length = max(len(word) for word in words)
        # If average word length > 15 or max > 20, likely gibberish
        if avg_word_length > 15 or max_word_length > 20:
            return True
    
    # Check 3: Very low vowel ratio (gibberish often lacks vowels)
    vowels = sum(1 for c in text_lower if c in 'aeiou')
    consonants = sum(1 for c in text_lower if c.isalpha() and c not in 'aeiou')
    if consonants > 0:
        vowel_ratio = vowels / (vowels + consonants)
        # If vowel ratio < 0.15 and text is long enough, likely gibberish
        if vowel_ratio < 0.15 and len(text) > 10:
            return True
    
    # Check 4: High ratio of numbers mixed with letters (like "78ewjfs89")
    number_letter_pattern = re.compile(r'\d+[a-z]+|[a-z]+\d+', re.IGNORECASE)
    matches = len(re.findall(number_letter_pattern, text))
    if len(words) > 0 and matches / len(words) > 0.5:
        return True
    
    # Check 5: No spaces and very long (single word gibberish)
    if ' ' not in text and len(text) > 15:
        # Check if it's mostly random characters
        if alphanumeric_ratio < 0.8:
            return True
    
    # Check 6: Very few actual words (using simple heuristic - words with vowels)
    words_with_vowels = sum(1 for word in words if any(v in word.lower() for v in 'aeiou'))
    if len(words) > 0:
        meaningful_word_ratio = words_with_vowels / len(words)
        # If less than 30% of words have vowels, likely gibberish
        if meaningful_word_ratio < 0.3 and len(words) >= 3:
            return True
    
    return False

def _error_response(error_msg: str):
    """Create error response"""
    return {
        "prediction": "Error",
        "confidence": 0,
        "credibility": 0,
        "sentiment": "Neutral",
        "sourceQuality": 0,
        "error": error_msg
    }