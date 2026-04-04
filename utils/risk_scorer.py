"""
Risk Scorer Module for Fraud Shield

This module provides risk scoring functionality to categorize
transactions as low, medium, or high risk based on fraud confidence.
"""

class RiskScorer:
    """
    Class for scoring transaction risk levels
    """

    def __init__(self, low_threshold=0.3, medium_threshold=0.7):
        """
        Initialize risk scorer with threshold values

        Parameters:
        low_threshold (float): Upper bound for low risk (default 0.3)
        medium_threshold (float): Upper bound for medium risk (default 0.7)
        """
        self.low_threshold = low_threshold
        self.medium_threshold = medium_threshold

    def score_transaction(self, confidence):
        """
        Score a transaction based on fraud confidence

        Parameters:
        confidence (float): Fraud confidence score (0.0-1.0)

        Returns:
        str: Risk level ('low', 'medium', 'high')
        """
        if confidence < self.low_threshold:
            return 'low'
        elif confidence < self.medium_threshold:
            return 'medium'
        else:
            return 'high'

    def get_risk_description(self, risk_level):
        """
        Get detailed description for risk level

        Parameters:
        risk_level (str): Risk level

        Returns:
        str: Description of the risk level
        """
        descriptions = {
            'low': 'Low risk - Transaction appears legitimate',
            'medium': 'Medium risk - Transaction requires additional verification',
            'high': 'High risk - Transaction is highly suspicious, immediate action recommended'
        }

        return descriptions.get(risk_level, 'Unknown risk level')