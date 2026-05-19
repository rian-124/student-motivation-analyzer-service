import joblib
import numpy as np
import os
import re
from flask import current_app
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

class PredictionService:
    _model = None
    _vectorizer = None
    _scaler = None
    _stopword_remover = None

    @classmethod
    def _initialize(cls):
        """Lazy load model and vectorizer."""
        if cls._model is None or cls._vectorizer is None:
            model_path = os.path.join(current_app.root_path, 'src', 'models', 'model.pkl')
            vec_path = os.path.join(current_app.root_path, 'src', 'models', 'vectorizer.pkl')
            scaler_path = os.path.join(current_app.root_path, 'src', 'models', 'scaler.pkl')
            
            if not os.path.exists(model_path) or not os.path.exists(vec_path):
                current_app.logger.error(f"Model files not found! Ensure model.pkl and vectorizer.pkl are in {os.path.dirname(model_path)}")
                raise FileNotFoundError("AI Model files missing")
            
            cls._model = joblib.load(model_path)
            cls._vectorizer = joblib.load(vec_path)
            cls._scaler = joblib.load(scaler_path)
            
            factory = StopWordRemoverFactory()
            cls._stopword_remover = factory.create_stop_word_remover()

    @classmethod
    def clean_text(cls, text):
        if text is None or str(text).strip() == "":
            return ""
        
        text = str(text).lower()
        text = re.sub(r"[^\w\s]", "", text)
        
        if cls._stopword_remover is None:
            factory = StopWordRemoverFactory()
            cls._stopword_remover = factory.create_stop_word_remover()
            
        text = cls._stopword_remover.remove(text)
        return text.strip()

    @classmethod
    def predict(cls, text, mfcc_features):
        """
        Predict motivation based on text and audio features.
        """
        cls._initialize()
        
        # 1. Preprocess Text
        clean_text = cls.clean_text(text)
        X_text = cls._vectorizer.transform([clean_text]).toarray()
        
        # 2. Preprocess Audio
        X_audio = np.array(mfcc_features).reshape(1, -1)
        
        # 3. Feature Fusion (Concatenate)
        X = np.hstack((X_text, X_audio))

        # 4. Scaling 
        X = cls._scaler.transform(X)
        
        # 5. Predict
        prediction = cls._model.predict(X)[0]
        probabilities = cls._model.predict_proba(X)[0]
        
        
        return {
            "prediction": str(prediction),
            "confidence": float(np.max(probabilities)),
            "probabilities": probabilities.tolist()
        }
