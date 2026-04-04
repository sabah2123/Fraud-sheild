"""
Real-Time Transaction Checker Module for Fraud Shield

This module provides functionality to check individual transactions
in real-time using the trained fraud detection model.
"""

import pandas as pd
import numpy as np
import joblib

class RealTimeChecker:
    """
    Class for real-time fraud detection on individual transactions
    """

    def __init__(self, model_path):
        """
        Initialize the real-time checker with a trained model

        Parameters:
        model_path (str): Path to the saved model file
        """
        self.model = joblib.load(model_path)
        self.location_encoder = joblib.load('models/location_encoder.pkl')
        self.category_encoder = joblib.load('models/category_encoder.pkl')

    def preprocess_transaction(self, transaction):
        """
        Preprocess a single transaction for model prediction

        Parameters:
        transaction (dict): Transaction details

        Returns:
        pd.DataFrame: Preprocessed transaction data
        """
        # Handle unknown categories (use most frequent or default)
        try:
            location_encoded = self.location_encoder.transform([transaction['location']])[0]
        except ValueError:
            # If location not seen during training, use the first encoded value
            location_encoded = 0

        try:
            category_encoded = self.category_encoder.transform([transaction['merchant_category']])[0]
        except ValueError:
            # If category not seen during training, use the first encoded value
            category_encoded = 0

        # Create feature array
        features = {
            'amount': transaction['amount'],
            'hour': transaction['hour'],
            'location_encoded': location_encoded,
            'category_encoded': category_encoded,
            'customer_age': transaction['customer_age']
        }

        return pd.DataFrame([features])

    def check_transaction(self, transaction):
        """
        Check a transaction for fraud

        Parameters:
        transaction (dict): Transaction details

        Returns:
        dict: Prediction results including prediction and confidence
        """
        # Preprocess transaction
        X = self.preprocess_transaction(transaction)

        # Get prediction and confidence
        prediction = self.model.predict(X)[0]
        confidence = self.model.predict_proba(X)[0][1]  # Probability of fraud (class 1)

        result = {
            'prediction': prediction,
            'confidence': confidence,
            'is_fraud': bool(prediction),
            'risk_score': confidence  # Higher score = higher risk
        }

        return result