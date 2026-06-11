"""
predict.py
──────────
Inference utilities for the customer conversion model.
Load saved artifacts and score new customers.
"""

import json
import warnings
import numpy as np
import pandas as pd
import joblib

warnings.filterwarnings("ignore")

# Feature engineering must mirror src/preprocessing.py exactly
_ENGINEERED = ["CTR_x_CVR", "Spend_per_Visit", "Engagement_Score", "Revenue_Potential"]


def _engineer(row: pd.DataFrame) -> pd.DataFrame:
    row = row.copy()
    row["CTR_x_CVR"]         = row["ClickThroughRate"] * row["ConversionRate"]
    row["Spend_per_Visit"]   = row["AdSpend"] / (row["WebsiteVisits"] + 1)
    row["Engagement_Score"]  = (
        row["EmailOpens"] + row["EmailClicks"] + row["SocialShares"]
    ) / 3
    row["Revenue_Potential"] = row["Income"] * row["PreviousPurchases"]
    return row


class ConversionPredictor:
    """
    Wraps the saved XGBoost model + scaler + encoders for easy inference.

    Usage
    -----
    >>> predictor = ConversionPredictor()
    >>> result = predictor.predict({
    ...     'Age': 35, 'Gender': 'Male', 'Income': 75000,
    ...     'CampaignChannel': 'Email', 'CampaignType': 'Retention',
    ...     'AdSpend': 2500.0, 'ClickThroughRate': 0.18, 'ConversionRate': 0.12,
    ...     'WebsiteVisits': 25, 'PagesPerVisit': 4.5, 'TimeOnSite': 10.2,
    ...     'SocialShares': 12, 'EmailOpens': 8, 'EmailClicks': 5,
    ...     'PreviousPurchases': 3, 'LoyaltyPoints': 1800,
    ... })
    >>> print(result)
    """

    def __init__(self, model_dir: str = "models"):
        self.model    = joblib.load(f"{model_dir}/best_model_xgb.pkl")
        self.scaler   = joblib.load(f"{model_dir}/scaler.pkl")
        self.le_dict  = joblib.load(f"{model_dir}/label_encoders.pkl")

        with open(f"{model_dir}/model_metadata.json") as fh:
            self.meta = json.load(fh)

        self.feature_names = self.meta["features"]
        self.threshold     = self.meta["best_threshold"]

    def _preprocess(self, customer: dict) -> np.ndarray:
        row = pd.DataFrame([customer])
        for col, le in self.le_dict.items():
            if col in row.columns:
                row[col] = le.transform(row[col])
        row = _engineer(row)
        return self.scaler.transform(row[self.feature_names].values)

    def predict(self, customer: dict) -> dict:
        """
        Score a single customer record.

        Parameters
        ----------
        customer : dict
            Raw customer features (before encoding / engineering).

        Returns
        -------
        dict with keys:
            probability       – P(conversion)
            prediction        – 0 or 1
            label             – human-readable outcome
            confidence_bucket – 'Low' / 'Medium' / 'High'
        """
        X = self._preprocess(customer)
        prob = float(self.model.predict_proba(X)[0, 1])
        pred = int(prob >= self.threshold)
        bucket = (
            "High"   if prob >= 0.80 else
            "Medium" if prob >= 0.50 else
            "Low"
        )
        return {
            "probability":        round(prob, 4),
            "prediction":         pred,
            "label":              "Will Convert" if pred else "Will NOT Convert",
            "confidence_bucket":  bucket,
        }

    def predict_batch(self, customers: list[dict]) -> list[dict]:
        """Score a list of customer dicts. Returns list of result dicts."""
        return [self.predict(c) for c in customers]

    def predict_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add prediction columns to a copy of df.
        Expects the same raw columns as a single customer dict.
        """
        out = df.copy()
        records = df.to_dict(orient="records")
        results = self.predict_batch(records)
        out["pred_probability"]  = [r["probability"]       for r in results]
        out["pred_label"]        = [r["label"]              for r in results]
        out["conf_bucket"]       = [r["confidence_bucket"]  for r in results]
        return out


# ── CLI convenience ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    sample = {
        "Age": 35, "Gender": "Male", "Income": 75000,
        "CampaignChannel": "Email", "CampaignType": "Retention",
        "AdSpend": 2500.0, "ClickThroughRate": 0.18, "ConversionRate": 0.12,
        "WebsiteVisits": 25, "PagesPerVisit": 4.5, "TimeOnSite": 10.2,
        "SocialShares": 12, "EmailOpens": 8, "EmailClicks": 5,
        "PreviousPurchases": 3, "LoyaltyPoints": 1800,
    }

    predictor = ConversionPredictor(model_dir="models")
    result    = predictor.predict(sample)

    print("Sample prediction:")
    for k, v in result.items():
        print(f"  {k}: {v}")
