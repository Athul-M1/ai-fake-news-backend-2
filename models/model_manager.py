import joblib
import os
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from config.settings import config

class ModelManager:
    """Manages ML model training, loading, and prediction"""
    
    def __init__(self):
        self.model = None
        self.vectorizer = None
        self.model_trained = False
    
    def load_saved_model(self) -> bool:
        """Load previously trained model"""
        try:
            if (os.path.exists(config.MODEL_PATH) and 
                os.path.exists(config.VECTORIZER_PATH)):
                print("📦 Loading saved model...")
                self.model = joblib.load(config.MODEL_PATH)
                self.vectorizer = joblib.load(config.VECTORIZER_PATH)
                self.model_trained = True
                print("✅ Model loaded successfully!")
                return True
        except Exception as e:
            print(f"⚠️ Could not load saved model: {e}")
        
        return False
    
    def train_model(self) -> bool:
        """Train model from CSV files"""
        try:
            print("📊 Loading datasets...")
            
            # Load datasets
            true_df = pd.read_csv(config.TRUE_DATA_PATH)
            fake_df = pd.read_csv(config.FAKE_DATA_PATH)
            
            print(f"✅ Loaded {len(true_df)} real and {len(fake_df)} fake articles")
            
            # Find text column
            text_column = self._find_text_column(true_df)
            print(f"📝 Using column: '{text_column}'")
            
            # Prepare data
            true_df['label'] = 0  # Real
            fake_df['label'] = 1  # Fake
            
            # Combine and clean
            df = self._prepare_data(true_df, fake_df, text_column)
            print(f"🔧 Processing {len(df)} articles...")
            
            # Split data
            X = df[text_column]
            y = df['label']
            
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            # Create features and train
            self._train_vectorizer(X_train)
            
            X_train_vec = self.vectorizer.transform(X_train)
            X_test_vec = self.vectorizer.transform(X_test)
            
            self._train_classifier(X_train_vec, y_train, X_test_vec, y_test)
            
            # Save model
            self._save_model()
            
            self.model_trained = True
            print("✅ Model trained and saved!")
            return True
            
        except Exception as e:
            print(f"❌ Training error: {str(e)}")
            import traceback
            traceback.print_exc()
            return False
    
    def predict(self, text: str) -> float:
        """Predict fake probability (0-1)"""
        if not self.model_trained or not self.model or not self.vectorizer:
            # If model not trained, return slightly higher default to be more cautious
            return 0.55  # Slightly biased towards fake detection
        
        try:
            text_vec = self.vectorizer.transform([text])
            probabilities = self.model.predict_proba(text_vec)[0]
            
            if len(probabilities) >= 2:
                # probabilities[0] = real (label 0), probabilities[1] = fake (label 1)
                fake_prob = probabilities[1]
                # Ensure we return a meaningful probability (not exactly 0 or 1)
                return max(0.01, min(0.99, fake_prob))
            else:
                prediction = self.model.predict(text_vec)[0]
                return 0.8 if prediction == 1 else 0.2
        except Exception as e:
            print(f"ML prediction error: {e}")
            return 0.55  # Slightly biased towards fake detection on error
    
    def _find_text_column(self, df: pd.DataFrame) -> str:
        """Find the text column in dataframe"""
        possible_columns = ['text', 'content', 'article', 'title', 'headline', 'message']
        
        for col in possible_columns:
            if col in df.columns:
                return col
        
        return df.columns[0]  # Fallback to first column
    
    def _prepare_data(self, true_df: pd.DataFrame, fake_df: pd.DataFrame, 
                     text_column: str) -> pd.DataFrame:
        """Prepare and clean data"""
        # Combine
        df = pd.concat([true_df[[text_column, 'label']], 
                       fake_df[[text_column, 'label']]], ignore_index=True)
        
        # Clean data
        df = df.dropna()
        df[text_column] = df[text_column].astype(str).str.strip()
        
        # Remove empty texts
        df = df[df[text_column].str.len() > 10]
        
        # Shuffle
        return df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    def _train_vectorizer(self, X_train):
        """Train TF-IDF vectorizer"""
        print("🔨 Creating TF-IDF features...")
        self.vectorizer = TfidfVectorizer(
            max_features=config.TFIDF_MAX_FEATURES,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.9
        )
        self.vectorizer.fit(X_train)
    
    def _train_classifier(self, X_train_vec, y_train, X_test_vec, y_test):
        """Train Random Forest classifier with better parameters"""
        print("🤖 Training model with optimized parameters...")
        
        # Check class distribution
        unique, counts = np.unique(y_train, return_counts=True)
        print(f"Class distribution in training: {dict(zip(unique, counts))}")
        
        # Adjust class weights if imbalanced
        class_weights = 'balanced'
        if len(counts) == 2:
            n_samples = len(y_train)
            n_classes = 2
            weight_0 = n_samples / (n_classes * counts[0])
            weight_1 = n_samples / (n_classes * counts[1])
            class_weights = {0: weight_0, 1: weight_1}
            print(f"Class weights: {class_weights}")
        
        # Use more aggressive parameters
        self.model = RandomForestClassifier(
            n_estimators=200,          # More trees
            max_depth=25,              # Deeper trees
            min_samples_split=3,       # More sensitive
            min_samples_leaf=1,        # More sensitive
            max_features='sqrt',       # Better for text
            random_state=42,
            class_weight=class_weights,  # Handle imbalance
            n_jobs=-1,
            bootstrap=True,
            oob_score=True  # Out-of-bag score
        )
        
        self.model.fit(X_train_vec, y_train)
        
        # Evaluate
        train_acc = self.model.score(X_train_vec, y_train)
        test_acc = self.model.score(X_test_vec, y_test)
        
        # Feature importance
        if hasattr(self.model, 'feature_importances_'):
            if self.vectorizer:
                feature_names = self.vectorizer.get_feature_names_out()
                importances = self.model.feature_importances_
                top_n = 10
                
                # Get top important features
                indices = np.argsort(importances)[-top_n:]
                print(f"\n🔝 Top {top_n} important features:")
                for i in indices[::-1]:
                    if i < len(feature_names):
                        print(f"   {feature_names[i]}: {importances[i]:.4f}")
        
        print(f"🎯 Training Accuracy: {train_acc:.2%}")
        print(f"🎯 Testing Accuracy: {test_acc:.2%}")
        print(f"🎯 OOB Score: {self.model.oob_score_:.2%}" if hasattr(self.model, 'oob_score_') else "")
    
    def _save_model(self):
        """Save model and vectorizer"""
        joblib.dump(self.model, config.MODEL_PATH)
        joblib.dump(self.vectorizer, config.VECTORIZER_PATH)