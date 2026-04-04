# Fraud Shield - Advanced Fraud Detection System

## Overview

Fraud Shield is a comprehensive fraud detection system designed specifically for fintech companies. It uses machine learning algorithms to identify fraudulent transactions in real-time, providing risk scoring, alerting capabilities, and detailed analytics.

## Features

### 🔍 Fraud Detection
- **Random Forest Model**: High-accuracy fraud detection using ensemble learning
- **Real-time Analysis**: Instant transaction verification with confidence scores
- **Risk Scoring**: Automatic categorization (Low/Medium/High risk)

### 📊 Analytics & Visualization
- **Transaction Patterns**: Analyze fraud patterns by time, location, and merchant category
- **Model Performance**: Confusion matrix and ROC curve analysis
- **Business Impact**: Calculate estimated money saved from fraud prevention

### 🚨 Alert System
- **High-Risk Alerts**: Immediate notifications for suspicious transactions
- **Configurable Thresholds**: Customizable risk thresholds
- **Alert History**: Track and review past alerts

### 💼 Business Intelligence
- **Cost Savings**: Estimate financial impact of fraud detection
- **Performance Metrics**: Accuracy, precision, recall, and AUC scores
- **Comprehensive Reporting**: Detailed fraud analysis reports

## Installation

1. **Clone the repository** (if applicable) or ensure all files are in place
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the system**:
   ```bash
   python main.py
   ```

## Usage

### Main Menu Options

1. **Generate Synthetic Dataset**: Create realistic transaction data for testing
2. **Train Fraud Model**: Train the Random Forest model on transaction data
3. **Real-Time Checker**: Analyze individual transactions for fraud
4. **Visualizations**: View fraud patterns and model performance
5. **Business Metrics**: Calculate impact and savings

### Dataset Features

The system uses the following transaction features:
- **Transaction Amount**: Dollar value of the transaction
- **Time**: Hour of day (0-23)
- **Location**: Geographic location (city)
- **Merchant Category**: Type of merchant (grocery, online, retail, etc.)
- **Customer Age**: Age of the customer

## Technical Details

### Model Architecture
- **Algorithm**: Random Forest Classifier
- **Features**: 5 engineered features
- **Class Balancing**: Handles imbalanced fraud datasets
- **Evaluation**: AUC-ROC, Precision, Recall, Accuracy

### Dependencies
- pandas: Data manipulation
- scikit-learn: Machine learning
- numpy: Numerical computing
- matplotlib: Data visualization
- seaborn: Statistical visualization
- joblib: Model serialization

## File Structure
```
fraud-shield/
├── main.py                 # Main application entry point
├── requirements.txt        # Python dependencies
├── README.md              # This file
├── data/
│   └── transactions.csv   # Generated transaction dataset
├── models/
│   ├── fraud_model.pkl    # Trained model
│   ├── location_encoder.pkl
│   └── category_encoder.pkl
└── utils/
    ├── data_generator.py  # Synthetic data generation
    ├── model_trainer.py   # Model training utilities
    ├── real_time_checker.py # Real-time prediction
    ├── risk_scorer.py     # Risk level classification
    ├── visualizations.py  # Data visualization
    ├── alert_system.py    # Alert management
    └── business_metrics.py # Business impact calculation
```

## Contributing

This system is designed to be modular and extensible. To add new features:

1. Create new utility modules in the `utils/` directory
2. Update the main menu in `main.py`
3. Add appropriate imports and function calls
4. Test thoroughly with synthetic data

## License

This project is provided as-is for educational and demonstration purposes.

## Disclaimer

This is a demonstration system using synthetic data. In production environments, consult with domain experts and use real transaction data with proper security measures.
A machine learning model that detects fraudulent transaction patterns in real time, helping fintech companies reduce financial losses and improve compliance with AML regulations.
