"""
Hate Speech Detection Model module.
Implements machine learning models for detecting hate speech using NLTK and scikit-learn.
"""

import numpy as np
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import joblib
import os


class HateSpeechDetectionModel:
    """Machine learning model for hate speech detection."""
    
    def __init__(self, model_type='naive_bayes', vectorizer_type='tfidf'):
        """
        Initialize the hate speech detection model.
        
        Args:
            model_type (str): Type of classifier ('naive_bayes', 'random_forest', 'svm')
            vectorizer_type (str): Type of vectorizer ('tfidf' or 'count')
        """
        self.model_type = model_type
        self.vectorizer_type = vectorizer_type
        
        # Initialize vectorizer
        if vectorizer_type == 'tfidf':
            self.vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
        else:
            self.vectorizer = CountVectorizer(max_features=5000, ngram_range=(1, 2))
        
        # Initialize classifier
        if model_type == 'naive_bayes':
            self.classifier = MultinomialNB(alpha=1.0)
        elif model_type == 'random_forest':
            self.classifier = RandomForestClassifier(n_estimators=100, random_state=42)
        elif model_type == 'svm':
            self.classifier = LinearSVC(max_iter=1000, random_state=42)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        self.is_trained = False
    
    def train(self, texts, labels):
        """
        Train the model on provided texts and labels.
        
        Args:
            texts (list): List of text samples
            labels (list): List of corresponding labels (0 for non-hate, 1 for hate)
            
        Returns:
            dict: Training metrics
        """
        # Vectorize the texts
        X = self.vectorizer.fit_transform(texts)
        y = np.array(labels)
        
        # Train the classifier
        self.classifier.fit(X, y)
        self.is_trained = True
        
        # Calculate training metrics
        predictions = self.classifier.predict(X)
        metrics = {
            'accuracy': accuracy_score(y, predictions),
            'precision': precision_score(y, predictions, zero_division=0),
            'recall': recall_score(y, predictions, zero_division=0),
            'f1': f1_score(y, predictions, zero_division=0)
        }
        
        return metrics
    
    def evaluate(self, texts, labels):
        """
        Evaluate the model on test data.
        
        Args:
            texts (list): List of text samples
            labels (list): List of corresponding labels
            
        Returns:
            dict: Evaluation metrics
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before evaluation")
        
        X = self.vectorizer.transform(texts)
        y = np.array(labels)
        
        predictions = self.classifier.predict(X)
        
        metrics = {
            'accuracy': accuracy_score(y, predictions),
            'precision': precision_score(y, predictions, zero_division=0),
            'recall': recall_score(y, predictions, zero_division=0),
            'f1': f1_score(y, predictions, zero_division=0),
            'confusion_matrix': confusion_matrix(y, predictions).tolist()
        }
        
        return metrics
    
    def predict(self, text):
        """
        Predict if a text contains hate speech.
        
        Args:
            text (str): Text to classify
            
        Returns:
            tuple: (prediction, confidence)
                - prediction (int): 1 for hate speech, 0 for non-hate
                - confidence (float): Confidence score between 0 and 1
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        X = self.vectorizer.transform([text])
        prediction = self.classifier.predict(X)[0]
        
        # Get probability/confidence
        if hasattr(self.classifier, 'predict_proba'):
            probabilities = self.classifier.predict_proba(X)[0]
            confidence = max(probabilities)
        else:
            # For SVM, use decision function
            decision = self.classifier.decision_function(X)[0]
            confidence = abs(decision) / (1 + abs(decision))
        
        return int(prediction), float(confidence)
    
    def save_model(self, filepath):
        """
        Save the trained model to disk.
        
        Args:
            filepath (str): Path to save the model
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        model_data = {
            'classifier': self.classifier,
            'vectorizer': self.vectorizer,
            'model_type': self.model_type,
            'vectorizer_type': self.vectorizer_type
        }
        
        joblib.dump(model_data, filepath)
    
    def load_model(self, filepath):
        """
        Load a previously trained model from disk.
        
        Args:
            filepath (str): Path to the saved model
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        model_data = joblib.load(filepath)
        self.classifier = model_data['classifier']
        self.vectorizer = model_data['vectorizer']
        self.model_type = model_data['model_type']
        self.vectorizer_type = model_data['vectorizer_type']
        self.is_trained = True


class ModelEnsemble:
    """Ensemble model combining multiple classifiers for better performance."""
    
    def __init__(self):
        self.models = []
        self.weights = []
    
    def add_model(self, model, weight=1.0):
        """
        Add a model to the ensemble.
        
        Args:
            model (HateSpeechDetectionModel): Model to add
            weight (float): Weight for this model in ensemble voting
        """
        self.models.append(model)
        self.weights.append(weight)
    
    def predict_ensemble(self, text):
        """
        Make prediction using ensemble voting.
        
        Args:
            text (str): Text to classify
            
        Returns:
            tuple: (prediction, confidence, individual_predictions)
        """
        if not self.models:
            raise ValueError("No models in ensemble")
        
        predictions = []
        confidences = []
        
        for model in self.models:
            pred, conf = model.predict(text)
            predictions.append(pred)
            confidences.append(conf)
        
        # Weighted voting
        total_weight = sum(self.weights)
        weighted_sum = sum(p * w for p, w in zip(predictions, self.weights))
        final_prediction = 1 if weighted_sum / total_weight > 0.5 else 0
        
        # Average confidence
        avg_confidence = sum(confidences) / len(confidences)
        
        return final_prediction, avg_confidence, predictions
