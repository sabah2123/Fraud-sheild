"""
Fraud Shield - Advanced Fraud Detection System for Fintech Companies

This system provides comprehensive fraud detection capabilities including:
- Machine learning-based fraud detection using Random Forest
- Real-time transaction analysis
- Risk scoring and alerting
- Data visualization and business impact analysis
- Interactive menu-driven interface

Author: AI Assistant
Date: April 2026
"""

import os
import sys
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from datetime import datetime, timedelta
import random

# Import utility modules
from utils.data_generator import generate_transaction_data
from utils.model_trainer import train_fraud_model
from utils.real_time_checker import RealTimeChecker
from utils.risk_scorer import RiskScorer
from utils.visualizations import FraudVisualizer
from utils.alert_system import AlertSystem
from utils.business_metrics import BusinessMetricsCalculator

def main_menu():
    """
    Main menu system for Fraud Shield
    Provides navigation to all system features
    """
    while True:
        print("\n" + "="*50)
        print("        FRAUD SHIELD - MAIN MENU")
        print("="*50)
        print("1. Generate Synthetic Transaction Dataset")
        print("2. Train Fraud Detection Model")
        print("3. Real-Time Transaction Checker")
        print("4. View Fraud Analysis Visualizations")
        print("5. Business Impact Analysis")
        print("6. Exit")
        print("="*50)

        choice = input("Enter your choice (1-6): ").strip()

        if choice == '1':
            generate_dataset_menu()
        elif choice == '2':
            train_model_menu()
        elif choice == '3':
            real_time_checker_menu()
        elif choice == '4':
            visualizations_menu()
        elif choice == '5':
            business_metrics_menu()
        elif choice == '6':
            print("Thank you for using Fraud Shield!")
            sys.exit(0)
        else:
            print("Invalid choice. Please try again.")

def generate_dataset_menu():
    """
    Menu for dataset generation options
    """
    print("\n--- Dataset Generation ---")
    num_transactions = int(input("Enter number of transactions to generate (default 10000): ") or 10000)
    fraud_rate = float(input("Enter fraud rate (0.01-0.10, default 0.05): ") or 0.05)

    print(f"Generating {num_transactions} transactions with {fraud_rate*100}% fraud rate...")
    dataset = generate_transaction_data(num_transactions, fraud_rate)
    dataset.to_csv('data/transactions.csv', index=False)
    print(f"Dataset saved to data/transactions.csv")
    print(f"Dataset shape: {dataset.shape}")
    print(f"Fraud transactions: {dataset['is_fraud'].sum()}")
    print(f"Legitimate transactions: {len(dataset) - dataset['is_fraud'].sum()}")

def train_model_menu():
    """
    Menu for model training
    """
    print("\n--- Model Training ---")
    if not os.path.exists('data/transactions.csv'):
        print("Dataset not found. Please generate dataset first.")
        return

    print("Training Random Forest model...")
    model, metrics = train_fraud_model('data/transactions.csv')
    joblib.dump(model, 'models/fraud_model.pkl')
    print("Model trained and saved to models/fraud_model.pkl")
    print(".3f")
    print(".3f")

def real_time_checker_menu():
    """
    Menu for real-time transaction checking
    """
    print("\n--- Real-Time Transaction Checker ---")
    if not os.path.exists('models/fraud_model.pkl'):
        print("Model not found. Please train model first.")
        return

    checker = RealTimeChecker('models/fraud_model.pkl')
    risk_scorer = RiskScorer()
    alert_system = AlertSystem()

    while True:
        print("\nEnter transaction details:")
        try:
            amount = float(input("Transaction amount: "))
            hour = int(input("Hour of day (0-23): "))
            location = input("Location (city): ")
            merchant_category = input("Merchant category (grocery/online/retail/travel/entertainment): ")
            customer_age = int(input("Customer age: "))

            # Create transaction dict
            transaction = {
                'amount': amount,
                'hour': hour,
                'location': location,
                'merchant_category': merchant_category,
                'customer_age': customer_age
            }

            # Get prediction
            result = checker.check_transaction(transaction)
            risk_level = risk_scorer.score_transaction(result['confidence'])

            print("\n--- FRAUD ANALYSIS RESULT ---")
            print(f"Fraud Prediction: {'FRAUDULENT' if result['prediction'] == 1 else 'LEGITIMATE'}")
            print(".3f")
            print(f"Risk Level: {risk_level.upper()}")

            # Alert system
            if risk_level == 'high':
                alert_system.send_alert(transaction, result['confidence'])

        except ValueError:
            print("Invalid input. Please enter numeric values where required.")

        if input("\nCheck another transaction? (y/n): ").lower() != 'y':
            break

def visualizations_menu():
    """
    Menu for viewing visualizations
    """
    print("\n--- Fraud Analysis Visualizations ---")
    if not os.path.exists('data/transactions.csv'):
        print("Dataset not found. Please generate dataset first.")
        return

    visualizer = FraudVisualizer('data/transactions.csv')

    while True:
        print("\nVisualization Options:")
        print("1. Transaction Amount Distribution")
        print("2. Fraud Patterns by Hour")
        print("3. Fraud by Merchant Category")
        print("4. Age Distribution")
        print("5. Model Performance (Confusion Matrix)")
        print("6. ROC Curve")
        print("7. Back to Main Menu")

        choice = input("Enter choice (1-7): ").strip()

        if choice == '1':
            visualizer.plot_amount_distribution()
        elif choice == '2':
            visualizer.plot_fraud_by_hour()
        elif choice == '3':
            visualizer.plot_fraud_by_category()
        elif choice == '4':
            visualizer.plot_age_distribution()
        elif choice == '5':
            if os.path.exists('models/fraud_model.pkl'):
                visualizer.plot_confusion_matrix('models/fraud_model.pkl')
            else:
                print("Model not found. Please train model first.")
        elif choice == '6':
            if os.path.exists('models/fraud_model.pkl'):
                visualizer.plot_roc_curve('models/fraud_model.pkl')
            else:
                print("Model not found. Please train model first.")
        elif choice == '7':
            break
        else:
            print("Invalid choice.")

def business_metrics_menu():
    """
    Menu for business impact analysis
    """
    print("\n--- Business Impact Analysis ---")
    if not os.path.exists('data/transactions.csv') or not os.path.exists('models/fraud_model.pkl'):
        print("Dataset and model required. Please generate dataset and train model first.")
        return

    calculator = BusinessMetricsCalculator('data/transactions.csv', 'models/fraud_model.pkl')
    metrics = calculator.calculate_metrics()

    print("\n--- BUSINESS IMPACT METRICS ---")
    print(f"Total Transactions Analyzed: {metrics['total_transactions']:,}")
    print(f"Fraud Cases Detected: {metrics['fraud_detected']:,}")
    print(f"False Positives: {metrics['false_positives']:,}")
    print(f"Potential Money Saved: ${metrics['money_saved']:,.2f}")
    print(f"Detection Accuracy: {metrics['accuracy']:.1%}")
    print(f"Precision: {metrics['precision']:.1%}")
    print(f"Recall: {metrics['recall']:.1%}")

if __name__ == "__main__":
    print("Welcome to Fraud Shield - Advanced Fraud Detection System")
    print("Initializing system...")

    # Create necessary directories if they don't exist
    os.makedirs('data', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    os.makedirs('utils', exist_ok=True)

    main_menu()