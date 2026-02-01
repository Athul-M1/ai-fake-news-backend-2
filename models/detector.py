import re
from config.settings import config

class FakeNewsDetector:
    """Main detector class with rule-based analysis"""
    
    def __init__(self):
        # Rule-based patterns for fake news detection
        self.fake_indicators = [
            r'\b(?:breaking|shocking|unbelievable|secret|exposed|alert)\b',
            r'\b(?:won\'t believe|mind.?blowing|blow your mind|you won\'t believe)\b',
            r'\b(?:miracle.?cure|doctors.?hate|big.?pharma|hidden.?truth)\b',
            r'\b(?:they don\'t want you to know|government.?hiding)\b'
        ]
        
        self.reliable_domains = config.RELIABLE_DOMAINS
        self.unreliable_domains = config.UNRELIABLE_DOMAINS
    
    def extract_text_features(self, text: str) -> dict:
        """Extract features for rule-based analysis"""
        words = text.split()
        
        # More comprehensive features
        features = {
            'text_length': len(text),
            'word_count': len(words),
            'exclamation_count': text.count('!'),
            'question_count': text.count('?'),
            'ellipsis_count': text.count('...'),
            'caps_ratio': sum(1 for c in text[:200] if c.isupper()) / max(len(text[:200]), 1),
            'all_caps_words': sum(1 for word in words if len(word) > 2 and word.isupper()),
            'fake_pattern_count': 0,
            'has_url': 1 if 'http' in text.lower() else 0,
            'has_quotes': 1 if '"' in text or "'" in text else 0,
            'avg_word_length': sum(len(word) for word in words) / max(len(words), 1),
            'emotional_score': 0,
        } 
        # Check for fake news patterns
        text_lower = text.lower()
        
        # More comprehensive fake indicators
        fake_indicators = [
            # Sensational words
            r'\b(?:breaking|shocking|unbelievable|secret|exposed|alert|emergency)\b',
            # Clickbait phrases
            r'\b(?:won\'t believe|mind.?blowing|blow your mind|you won\'t believe|gone viral)\b',
            # Conspiracy words
            r'\b(?:miracle.?cure|doctors.?hate|big.?pharma|hidden.?truth|cover.?up)\b',
            # Authority challenging
            r'\b(?:they don\'t want you to know|government.?hiding|mainstream media|silent|censored)\b',
            # Urgency words
            r'\b(?:urgent|warning|danger|critical|important|must.?read|must.?see)\b',
            # Exaggeration
            r'\b(?:amazing|incredible|unbelievable|astounding|stunning|jaw.?dropping)\b'
        ]
        
        for pattern in fake_indicators:
            matches = re.findall(pattern, text_lower)
            features['fake_pattern_count'] += len(matches)
        
        # Emotional words
        emotional_words = ['shocking', 'amazing', 'horrifying', 'unbelievable',
                          'astonishing', 'stunning', 'outrageous', 'disgusting',
                          'terrifying', 'furious', 'angry', 'happy', 'sad']
        features['emotional_score'] = sum(1 for word in emotional_words if word in text_lower)
        
        return features

    def calculate_rule_score(self, features: dict) -> float:
        """Calculate fake probability based on rules (0-100)"""
        score = 0
        
        # 1. Exclamation marks (more sensitive - even 1 exclamation adds points)
        if features['exclamation_count'] > 0:
            score += min(45, 15 + features['exclamation_count'] * 10)
        
        # 2. ALL CAPS words (any caps words is suspicious)
        if features['all_caps_words'] > 0:
            score += min(35, 10 + features['all_caps_words'] * 8)
        
        # 3. Fake patterns (most important indicator - increased weight)
        if features['fake_pattern_count'] > 0:
            score += min(60, 20 + features['fake_pattern_count'] * 20)
        
        # 4. High caps ratio (lowered threshold)
        if features['caps_ratio'] > 0.15:  # Lowered from 0.2
            score += min(35, 15 + features['caps_ratio'] * 120)
        
        # 5. Emotional words (any emotional words add points)
        if features['emotional_score'] > 0:
            score += min(25, 5 + features['emotional_score'] * 6)
        
        # 6. Ellipsis (clickbait indicator)
        if features['ellipsis_count'] > 0:
            score += 15  # Increased from 10
        
        # 7. Multiple question marks (clickbait)
        if features['question_count'] > 2:
            score += min(20, (features['question_count'] - 2) * 5)
        
        # Base score for suspicious text characteristics
        if features['fake_pattern_count'] > 0 or features['exclamation_count'] > 0:
            score += 10  # Base suspicious score
        
        return min(95, score)