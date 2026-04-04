"""
Model Trainer Module for Fraud Shield

This module handles the training of the Random Forest fraud detection model,
including data preprocessing, model training, evaluation, and saving.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import LabelEncoder
import joblib

def preprocess_data(df):
    """
    Preprocess the transaction data for model training

    Parameters:
    df (pd.DataFrame): Raw transaction data

    Returns:
    tuple: (X, y) where X is features and y is target
    """
    # Create a copy to avoid modifying original data
    data = df.copy()

    # Encode categorical variables
    le_location = LabelEncoder()
    le_category = LabelEncoder()

    data['location_encoded'] = le_location.fit_transform(data['location'])
    data['category_encoded'] = le_category.fit_transform(data['merchant_category'])

    # Select features for model
    features = ['amount', 'hour', 'location_encoded', 'category_encoded', 'customer_age']
    X = data[features]
    y = data['is_fraud']

    return X, y, le_location, le_category

def train_fraud_model(data_path):
    """
    Train the Random Forest fraud detection model

    Parameters:
    data_path (str): Path to the transaction dataset CSV

    Returns:
    tuple: (trained_model, evaluation_metrics)
    """
    # Load data
    df = pd.read_csv(data_path)

    # Preprocess data
    X, y, le_location, le_category = preprocess_data(df)

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Initialize and train Random Forest model
    # Using class_weight='balanced' to handle imbalanced dataset
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        class_weight='balanced',
        n_jobs=-1
    )

    print("Training model...")
    model.fit(X_train, y_train)

    # Make predictions on test set
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    # Calculate evaluation metrics
    metrics = {
        'accuracy': model.score(X_test, y_test),
        'auc_score': roc_auc_score(y_test, y_pred_proba),
        'classification_report': classification_report(y_test, y_pred, output_dict=True),
        'confusion_matrix': confusion_matrix(y_test, y_pred)
    }

    # Save encoders for later use in real-time prediction
    joblib.dump(le_location, 'models/location_encoder.pkl')
    joblib.dump(le_category, 'models/category_encoder.pkl')

    return model, metrics