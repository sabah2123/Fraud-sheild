"""
Data Generator Module for Fraud Shield

This module generates realistic synthetic transaction data for training
and testing the fraud detection model. Features include transaction amount,
time, location, merchant category, customer age, and fraud labels.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

def generate_transaction_data(num_transactions=10000, fraud_rate=0.05):
    """
    Generate synthetic transaction dataset

    Parameters:
    num_transactions (int): Number of transactions to generate
    fraud_rate (float): Proportion of fraudulent transactions (0.0-1.0)

    Returns:
    pd.DataFrame: Generated transaction dataset
    """
    np.random.seed(42)  # For reproducible results
    random.seed(42)

    # Define possible values for categorical features
    locations = ['New York', 'Los Angeles', 'Chicago', 'Houston', 'Phoenix',
                 'Philadelphia', 'San Antonio', 'San Diego', 'Dallas', 'San Jose',
                 'Austin', 'Jacksonville', 'Fort Worth', 'Columbus', 'Charlotte']

    merchant_categories = ['grocery', 'online', 'retail', 'travel', 'entertainment',
                          'restaurant', 'gas_station', 'pharmacy', 'utilities', 'healthcare']

    # Generate transaction data
    data = []

    for i in range(num_transactions):
        # Determine if transaction is fraudulent
        is_fraud = np.random.random() < fraud_rate

        # Generate features based on fraud status
        if is_fraud:
            # Fraudulent transactions tend to be larger amounts
            amount = np.random.lognormal(mean=6, sigma=1.5)  # Higher amounts
            # More likely during odd hours
            hour = np.random.choice([1, 2, 3, 4, 5, 22, 23, 0], p=[0.15, 0.15, 0.15, 0.15, 0.1, 0.1, 0.1, 0.1])
            # More likely in certain locations
            location = np.random.choice(locations, p=[0.1, 0.1, 0.1, 0.08, 0.08, 0.08, 0.07, 0.07, 0.06, 0.06, 0.05, 0.05, 0.04, 0.04, 0.02])
            # Certain merchant categories more prone to fraud
            merchant_category = np.random.choice(merchant_categories, p=[0.05, 0.25, 0.15, 0.2, 0.1, 0.05, 0.05, 0.05, 0.05, 0.05])
            # Younger customers more likely to be victims
            customer_age = np.random.normal(35, 10)
            customer_age = max(18, min(80, int(customer_age)))
        else:
            # Legitimate transactions
            amount = np.random.lognormal(mean=4, sigma=1)  # Normal amounts
            hour = np.random.randint(0, 24)  # Uniform distribution for legitimate transactions
            location = np.random.choice(locations)
            merchant_category = np.random.choice(merchant_categories)
            customer_age = np.random.normal(45, 15)
            customer_age = max(18, min(80, int(customer_age)))

        # Generate transaction timestamp (last 30 days)
        days_ago = np.random.randint(0, 30)
        transaction_time = datetime.now() - timedelta(days=days_ago, hours=np.random.randint(0, 24), minutes=np.random.randint(0, 60))

        # Create transaction record
        transaction = {
            'transaction_id': f'TXN_{i+1:06d}',
            'amount': round(amount, 2),
            'hour': hour,
            'location': location,
            'merchant_category': merchant_category,
            'customer_age': customer_age,
            'transaction_time': transaction_time,
            'is_fraud': int(is_fraud)
        }

        data.append(transaction)

    # Convert to DataFrame
    df = pd.DataFrame(data)

    # Sort by transaction time
    df = df.sort_values('transaction_time').reset_index(drop=True)

    return df