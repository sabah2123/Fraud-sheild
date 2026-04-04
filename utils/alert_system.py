"""
Alert System Module for Fraud Shield

This module handles alerting for high-risk transactions,
providing immediate notifications when suspicious activity is detected.
"""

import datetime

class AlertSystem:
    """
    Class for handling fraud alerts and notifications
    """

    def __init__(self):
        """
        Initialize the alert system
        """
        self.alerts = []

    def send_alert(self, transaction, confidence):
        """
        Send an alert for a high-risk transaction

        Parameters:
        transaction (dict): Transaction details
        confidence (float): Fraud confidence score
        """
        alert = {
            'timestamp': datetime.datetime.now(),
            'transaction': transaction,
            'confidence': confidence,
            'alert_level': 'HIGH RISK FRAUD ALERT'
        }

        self.alerts.append(alert)

        # Print alert (in a real system, this would send email/SMS/push notification)
        print("\n" + "!"*60)
        print("🚨 HIGH RISK FRAUD ALERT 🚨")
        print("!"*60)
        print(f"Time: {alert['timestamp']}")
        print(f"Amount: ${transaction['amount']:.2f}")
        print(f"Location: {transaction['location']}")
        print(f"Merchant: {transaction['merchant_category']}")
        print(f"Customer Age: {transaction['customer_age']}")
        print(".3f")
        print("⚠️  IMMEDIATE ACTION REQUIRED ⚠️")
        print("!"*60)

    def get_recent_alerts(self, hours=24):
        """
        Get alerts from the last specified hours

        Parameters:
        hours (int): Number of hours to look back

        Returns:
        list: Recent alerts
        """
        cutoff_time = datetime.datetime.now() - datetime.timedelta(hours=hours)
        recent_alerts = [alert for alert in self.alerts if alert['timestamp'] > cutoff_time]
        return recent_alerts

    def get_alert_summary(self):
        """
        Get summary of alerts

        Returns:
        dict: Alert statistics
        """
        total_alerts = len(self.alerts)
        recent_alerts = len(self.get_recent_alerts(24))

        return {
            'total_alerts': total_alerts,
            'alerts_last_24h': recent_alerts
        }