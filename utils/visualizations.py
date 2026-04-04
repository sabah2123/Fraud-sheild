"""
Visualizations Module for Fraud Shield

This module provides comprehensive data visualization capabilities
for fraud analysis, including transaction distributions, fraud patterns,
and model performance metrics.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
import joblib
import numpy as np

class FraudVisualizer:
    """
    Class for creating fraud analysis visualizations
    """

    def __init__(self, data_path):
        """
        Initialize visualizer with dataset

        Parameters:
        data_path (str): Path to transaction dataset
        """
        self.df = pd.read_csv(data_path)
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")

    def plot_amount_distribution(self):
        """
        Plot distribution of transaction amounts
        """
        plt.figure(figsize=(12, 6))

        # Plot legitimate vs fraudulent amounts
        plt.subplot(1, 2, 1)
        sns.histplot(data=self.df, x='amount', hue='is_fraud',
                    bins=50, alpha=0.7, log_scale=True)
        plt.title('Transaction Amount Distribution')
        plt.xlabel('Amount (log scale)')
        plt.ylabel('Frequency')
        plt.legend(['Legitimate', 'Fraudulent'])

        # Box plot
        plt.subplot(1, 2, 2)
        sns.boxplot(data=self.df, x='is_fraud', y='amount', showfliers=False)
        plt.title('Transaction Amount by Fraud Status')
        plt.xlabel('Fraud Status (0=Legitimate, 1=Fraud)')
        plt.ylabel('Amount')
        plt.yscale('log')

        plt.tight_layout()
        plt.show()

    def plot_fraud_by_hour(self):
        """
        Plot fraud patterns by hour of day
        """
        plt.figure(figsize=(12, 6))

        # Calculate fraud rate by hour
        hourly_stats = self.df.groupby('hour').agg({
            'is_fraud': ['count', 'sum', 'mean']
        }).reset_index()
        hourly_stats.columns = ['hour', 'total_transactions', 'fraud_count', 'fraud_rate']

        plt.subplot(1, 2, 1)
        sns.barplot(data=hourly_stats, x='hour', y='fraud_rate')
        plt.title('Fraud Rate by Hour of Day')
        plt.xlabel('Hour')
        plt.ylabel('Fraud Rate')
        plt.xticks(range(0, 24, 2))

        plt.subplot(1, 2, 2)
        sns.barplot(data=hourly_stats, x='hour', y='fraud_count')
        plt.title('Fraud Count by Hour of Day')
        plt.xlabel('Hour')
        plt.ylabel('Number of Fraud Cases')
        plt.xticks(range(0, 24, 2))

        plt.tight_layout()
        plt.show()

    def plot_fraud_by_category(self):
        """
        Plot fraud patterns by merchant category
        """
        plt.figure(figsize=(14, 6))

        # Calculate fraud rate by category
        category_stats = self.df.groupby('merchant_category').agg({
            'is_fraud': ['count', 'sum', 'mean']
        }).reset_index()
        category_stats.columns = ['merchant_category', 'total_transactions', 'fraud_count', 'fraud_rate']
        category_stats = category_stats.sort_values('fraud_rate', ascending=False)

        plt.subplot(1, 2, 1)
        sns.barplot(data=category_stats, x='fraud_rate', y='merchant_category')
        plt.title('Fraud Rate by Merchant Category')
        plt.xlabel('Fraud Rate')
        plt.ylabel('Merchant Category')

        plt.subplot(1, 2, 2)
        sns.barplot(data=category_stats, x='fraud_count', y='merchant_category')
        plt.title('Fraud Count by Merchant Category')
        plt.xlabel('Number of Fraud Cases')
        plt.ylabel('Merchant Category')

        plt.tight_layout()
        plt.show()

    def plot_age_distribution(self):
        """
        Plot age distribution of customers
        """
        plt.figure(figsize=(10, 6))

        sns.histplot(data=self.df, x='customer_age', hue='is_fraud',
                    bins=20, alpha=0.7, stat='density', common_norm=False)
        plt.title('Customer Age Distribution by Fraud Status')
        plt.xlabel('Customer Age')
        plt.ylabel('Density')
        plt.legend(['Legitimate', 'Fraudulent'])

        plt.show()

    def plot_confusion_matrix(self, model_path):
        """
        Plot confusion matrix for model performance
        """
        # Load model and preprocess data
        model = joblib.load(model_path)
        from utils.model_trainer import preprocess_data
        X, y, _, _ = preprocess_data(self.df)

        # Get predictions
        y_pred = model.predict(X)

        # Create confusion matrix
        cm = confusion_matrix(y, y_pred)
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Legitimate', 'Fraudulent'],
                   yticklabels=['Legitimate', 'Fraudulent'])
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.show()

    def plot_roc_curve(self, model_path):
        """
        Plot ROC curve for model performance
        """
        # Load model and preprocess data
        model = joblib.load(model_path)
        from utils.model_trainer import preprocess_data
        X, y, _, _ = preprocess_data(self.df)

        # Get prediction probabilities
        y_pred_proba = model.predict_proba(X)[:, 1]

        # Calculate ROC curve
        fpr, tpr, thresholds = roc_curve(y, y_pred_proba)
        roc_auc = auc(fpr, tpr)

        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2,
                label='.2f')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        plt.show()