"""
Business Metrics Calculator Module for Fraud Shield

This module calculates business impact metrics including
estimated money saved by fraud detection and other KPIs.
"""

import pandas as pd
import numpy as np
import joblib

class BusinessMetricsCalculator:
    """
    Class for calculating business impact metrics
    """

    def __init__(self, data_path, model_path):
        """
        Initialize calculator with data and model

        Parameters:
        data_path (str): Path to transaction dataset
        model_path (str): Path to trained model
        """
        self.df = pd.read_csv(data_path)
        self.model = joblib.load(model_path)

    def calculate_metrics(self):
        """
        Calculate comprehensive business metrics

        Returns:
        dict: Business impact metrics
        """
        # Preprocess data
        from utils.model_trainer import preprocess_data
        X, y, _, _ = preprocess_data(self.df)

        # Get predictions
        y_pred = self.model.predict(X)
        y_pred_proba = self.model.predict_proba(X)[:, 1]

        # Basic metrics
        total_transactions = len(self.df)
        fraud_detected = np.sum((y == 1) & (y_pred == 1))
        false_positives = np.sum((y == 0) & (y_pred == 1))

        # Calculate accuracy, precision, recall
        from sklearn.metrics import accuracy_score, precision_score, recall_score
        accuracy = accuracy_score(y, y_pred)
        precision = precision_score(y, y_pred)
        recall = recall_score(y, y_pred)

        # Estimate money saved
        # Assume average fraud amount and cost savings
        fraud_amounts = self.df[self.df['is_fraud'] == 1]['amount']
        avg_fraud_amount = fraud_amounts.mean()

        # Money saved = fraud cases detected * average fraud amount
        # In reality, this would be more complex considering false positives, recovery rates, etc.
        money_saved = fraud_detected * avg_fraud_amount

        # Additional metrics
        fraud_prevention_rate = fraud_detected / self.df['is_fraud'].sum()
        false_positive_rate = false_positives / (len(self.df) - self.df['is_fraud'].sum())

        metrics = {
            'total_transactions': total_transactions,
            'fraud_detected': fraud_detected,
            'false_positives': false_positives,
            'money_saved': money_saved,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'fraud_prevention_rate': fraud_prevention_rate,
            'false_positive_rate': false_positive_rate,
            'avg_fraud_amount': avg_fraud_amount
        }

        return metrics