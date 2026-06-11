# Customer Conversion ML Pipeline

> Predict whether a customer will convert — using only their demographic profile, engagement behaviour, and purchase history.

---

## The Goal

Build a model that answers: **given what we know about a customer, will they convert?**

This means using only customer-generated signals — not campaign-level metrics like AdSpend, ClickThroughRate, or ConversionRate, which describe how a campaign performed overall and are not attributes of an individual customer.

---

## Results

| Metric | Score |
|---|---|
| Test ROC-AUC | **0.7353** |
| Test F1 Score | **0.9281** |
| Test Avg Precision | **0.9388** |
| Best Threshold | 0.30 |

> The ROC-AUC drop vs a campaign-features model (0.81 → 0.74) is expected and honest — campaign metrics were doing real predictive work, but they don't belong in a customer behaviour model.

Best model: **XGBoost (tuned via RandomizedSearchCV)**

---

## Features Used

| Feature | Group | Rationale |
|---|---|---|
| Age | Demographic | Purchase intent varies by life stage |
| Gender | Demographic | Segment-level conversion differences |
| Income | Demographic | Spending capacity |
| CampaignChannel | Preference | Which channel the customer responds to |
| CampaignType | Preference | Which campaign approach works for this customer |
| WebsiteVisits | Engagement | Frequency of interaction |
| PagesPerVisit | Engagement | Session depth |
| TimeOnSite | Engagement | Commitment per visit |
| SocialShares | Engagement | Content advocacy |
| EmailOpens | Engagement | Email receptiveness |
| EmailClicks | Engagement | Email action rate |
| PreviousPurchases | History | Strongest prior conversion signal |
| LoyaltyPoints | History | Long-term relationship depth |

## Features Dropped

| Feature | Reason |
|---|---|
| AdSpend | Campaign-level input, not a customer attribute |
| ClickThroughRate | Campaign-level aggregate metric |
| ConversionRate | Campaign-level aggregate metric |
| AdvertisingPlatform | Zero variance — all rows = `IsConfid` |
| AdvertisingTool | Zero variance — all rows = `ToolConfid` |
| CustomerID | Row identifier, no predictive signal |

No engineered features — all features are direct customer measurements that stand on their own.

---

## Project Structure

```
customer_conversion_ml/
├── data/
│   └── digital_marketing_campaign_dataset.csv
├── models/
│   ├── best_model_xgb.pkl       # Trained XGBoost model
│   ├── preprocessor.pkl         # Fitted ColumnTransformer (OHE + Scaler)
│   └── model_metadata.json      # Metrics, features, threshold, params
├── notebooks/
│   └── customer_conversion_pipeline.ipynb   # Fully executed notebook
├── reports/
│   ├── fig1_target_demographics.png
│   ├── fig2_campaign_conversion.png
│   ├── fig3_engagement_boxplots.png
│   ├── fig4_historical_behaviour.png
│   ├── fig5_correlation_heatmap.png
│   ├── fig6_roc_pr_curves.png
│   ├── fig7_model_comparison.png
│   ├── fig8_confusion_matrices.png
│   ├── fig9_final_evaluation.png
│   ├── fig10_shap_importance.png
│   └── fig11_shap_dependence.png
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   └── predict.py
├── requirements.txt
└── README.md
```

---

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/customer_conversion_pipeline.ipynb
```

## Inference

```python
from src.predict import ConversionPredictor

predictor = ConversionPredictor(model_dir="models")

result = predictor.predict({
    "Age": 35,
    "Gender": "Male",
    "Income": 75000,
    "CampaignChannel": "Email",
    "CampaignType": "Retention",
    "WebsiteVisits": 25,
    "PagesPerVisit": 4.5,
    "TimeOnSite": 10.2,
    "SocialShares": 12,
    "EmailOpens": 8,
    "EmailClicks": 5,
    "PreviousPurchases": 3,
    "LoyaltyPoints": 1800,
})
# {'probability': 0.91, 'prediction': 1, 'label': 'Will Convert', 'confidence_bucket': 'High'}
```

---

## Preprocessing

- **Categorical** (`Gender`, `CampaignChannel`, `CampaignType`): `OneHotEncoder(drop='first')` — no ordinal assumptions
- **Numeric** (10 features): `StandardScaler`
- **Class imbalance** (87.6% positive): `SMOTE` on training set only
- **Threshold tuning**: optimal F1 threshold found at 0.30 rather than default 0.50

---

## Model Comparison (Validation Set)

| Model | ROC-AUC | F1 | Avg Precision |
|---|---|---|---|
| Logistic Regression | 0.7775 | 0.7944 | — |
| Random Forest | 0.7900 | 0.9217 | — |
| XGBoost (base) | 0.7858 | 0.9374 | — |
| LightGBM | 0.7867 | 0.9397 | — |
| **XGBoost (tuned) ✓** | **CV 0.9767** | **0.9281** | **0.9388** |

---

## Key SHAP Findings

1. **LoyaltyPoints** — top driver; high loyalty is the strongest individual predictor of conversion
2. **PreviousPurchases** — past behaviour predicts future behaviour reliably
3. **Income** — spending capacity matters but is secondary to engagement signals
4. **TimeOnSite / WebsiteVisits** — engagement depth signals genuine purchase intent
5. **CampaignChannel / CampaignType** — meaningful variance in conversion rates across channels confirms these belong as customer preference signals
