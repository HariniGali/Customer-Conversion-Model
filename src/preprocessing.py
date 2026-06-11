"""
preprocessing.py
────────────────
Feature engineering and preprocessing utilities for the customer conversion pipeline.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE


# Columns to drop before training
DROP_COLS = ["CustomerID", "AdvertisingPlatform", "AdvertisingTool"]

# Categorical columns to label-encode
CAT_COLS = ["Gender", "CampaignChannel", "CampaignType"]

TARGET = "Conversion"


def load_data(path: str) -> pd.DataFrame:
    """Load the raw CSV and return a DataFrame."""
    df = pd.read_csv(path)
    print(f"[load_data] Loaded {df.shape[0]:,} rows × {df.shape[1]} columns")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add derived interaction/ratio features.
    Returns a new DataFrame (does not modify in place).
    """
    out = df.copy()
    out["CTR_x_CVR"]         = out["ClickThroughRate"] * out["ConversionRate"]
    out["Spend_per_Visit"]   = out["AdSpend"] / (out["WebsiteVisits"] + 1)
    out["Engagement_Score"]  = (
        out["EmailOpens"] + out["EmailClicks"] + out["SocialShares"]
    ) / 3
    out["Revenue_Potential"] = out["Income"] * out["PreviousPurchases"]
    return out


def encode_categoricals(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Label-encode CAT_COLS.
    Returns (encoded_df, le_dict) where le_dict maps column → fitted LabelEncoder.
    """
    out = df.copy()
    le_dict = {}
    for col in CAT_COLS:
        le = LabelEncoder()
        out[col] = le.fit_transform(out[col])
        le_dict[col] = le
        print(f"  [{col}] classes: {dict(enumerate(le.classes_))}")
    return out, le_dict


def build_feature_matrix(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list]:
    """
    Extract X (features) and y (target) after engineering and encoding.
    Returns (X, y, feature_names).
    """
    df_work = df.drop(columns=DROP_COLS, errors="ignore")
    df_work, _ = encode_categoricals(df_work)
    df_work = engineer_features(df_work)

    feature_names = [c for c in df_work.columns if c != TARGET]
    X = df_work[feature_names].values
    y = df_work[TARGET].values
    return X, y, feature_names


def split_data(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.15,
    val_frac: float = 0.18,
    random_state: int = 42,
):
    """
    Stratified train / validation / test split.
    val_frac is the fraction of (train+val) used for validation.
    Returns (X_train, X_val, X_test, y_train, y_val, y_test).
    """
    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=val_frac, random_state=random_state, stratify=y_tv
    )
    for split, ys in [("Train", y_train), ("Val", y_val), ("Test", y_test)]:
        print(f"  {split:<6} {len(ys):>5,} rows | positive rate: {ys.mean():.3f}")
    return X_train, X_val, X_test, y_train, y_val, y_test


def scale_and_resample(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    smote_k: int = 5,
    random_state: int = 42,
):
    """
    StandardScale + SMOTE on train set.
    Returns (X_train_res, X_val_s, X_test_s, y_train_res, fitted_scaler).
    """
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s   = scaler.transform(X_val)
    X_test_s  = scaler.transform(X_test)

    smote = SMOTE(random_state=random_state, k_neighbors=smote_k)
    X_train_res, y_train_res = smote.fit_resample(X_train_s, y_train)

    print(f"  Before SMOTE: {np.bincount(y_train)}")
    print(f"  After  SMOTE: {np.bincount(y_train_res)}")

    return X_train_res, X_val_s, X_test_s, y_train_res, scaler
