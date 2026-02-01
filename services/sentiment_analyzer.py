class SentimentAnalyzer:
    """Analyzes sentiment of text"""
    
    def __init__(self):
        self.positive_words = {
            'good', 'great', 'excellent', 'positive', 'success', 'improve',
            'benefit', 'achieve', 'progress', 'win', 'victory', 'hope'
        }
        
        self.negative_words = {
            'bad', 'terrible', 'horrible', 'negative', 'fail', 'worse',
            'problem', 'issue', 'danger', 'loss', 'defeat', 'scandal'
        }
        
        self.emotional_words = {
            'shocking', 'amazing', 'horrifying', 'unbelievable', 'astonishing',
            'stunning', 'outrageous', 'disgusting', 'incredible', 'furious'
        }
    
    def analyze(self, text: str) -> str:
        """Analyze sentiment and return category"""
        text_lower = text.lower()
        words = text_lower.split()
        
        # Count occurrences
        pos_count = sum(1 for word in words if word in self.positive_words)
        neg_count = sum(1 for word in words if word in self.negative_words)
        emo_count = sum(1 for word in words if word in self.emotional_words)
        
        # Determine sentiment category
        if emo_count >= 2:
            return "Emotional"
        elif pos_count > neg_count and pos_count > 0:
            return "Positive"
        elif neg_count > pos_count and neg_count > 0:
            return "Negative"
        else:
            return "Neutral"