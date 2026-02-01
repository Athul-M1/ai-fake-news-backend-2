import re

class FeatureExtractor:
    """Extracts features from text for analysis"""
    
    @staticmethod
    def extract_basic_features(text: str) -> dict:
        """Extract basic text features"""
        return {
            'text_length': len(text),
            'word_count': len(text.split()),
            'sentence_count': len(re.split(r'[.!?]+', text)),
            'avg_word_length': sum(len(word) for word in text.split()) / max(len(text.split()), 1),
            'exclamation_density': text.count('!') / max(len(text), 1) * 1000,
            'question_density': text.count('?') / max(len(text), 1) * 1000,
        }
    
    @staticmethod
    def extract_emotional_features(text: str) -> dict:
        """Extract emotional and sensational features"""
        emotional_words = ['shocking', 'amazing', 'horrifying', 'unbelievable',
                          'astonishing', 'stunning', 'outrageous', 'disgusting']
        
        sensational_phrases = ['you won\'t believe', 'mind blowing', 'gone viral',
                              'the truth about', 'what they don\'t want you to know']
        
        text_lower = text.lower()
        
        return {
            'emotional_word_count': sum(1 for word in emotional_words if word in text_lower),
            'sensational_phrase_count': sum(1 for phrase in sensational_phrases if phrase in text_lower),
            'all_caps_count': sum(1 for word in text.split() if word.isupper() and len(word) > 1),
        }