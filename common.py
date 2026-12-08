"""Shared loading, labels and explanation helpers for the Sales Funnel app."""
import json
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app_data")

BLUE, RED, GREEN, GREY = "#2B6CC4", "#B3261E", "#2E8540", "#C9D2DE"
MODEL_FILES = {"LightGBM": "lgbm_v2.pkl", "EBM": "ebm_v2.pkl",
               "Random Forest": "rf_v2.pkl", "Logistic Regression": "lr_v2.pkl"}
MODEL_COL = {"LightGBM": "p_lgbm", "EBM": "p_ebm", "Random Forest": "p_rf", "Logistic Regression": "p_lr"}
MODELS = list(MODEL_FILES)

LABELS = {
    "recency_days": "Days since last visit",
    "n_sessions": "Number of visits",
    "active_days": "Days active",
    "events_per_session": "Actions per visit",
    "n_views": "Product views",
    "n_carts": "Cart adds",
    "n_removes": "Cart removals",
    "events_last_30d": "Actions in the last 30 days",
    "cart_per_view": "Cart adds per view",
    "furthest_stage": "Furthest funnel stage reached",
    "n_purchases": "Items bought before",
    "total_spend": "Total spent before",
    "avg_price_viewed": "Average price of products viewed",
    "tenure_days": "Days since first visit",
    "days_since_last_purchase": "Days since last purchase",
    "days_since_last_cart": "Days since last cart add",
    "events_last_7d": "Actions in the last 7 days",
    "activity_trend": "January vs December activity",
    "n_orders": "Past orders",
    "avg_order_value": "Average order value",
    "user_cart_abandon_rate": "Share of carts abandoned",
    "avg_session_minutes": "Minutes per visit",
    "avg_days_between_visits": "Days between visits",
    "n_unique_products": "Different products explored",
}
STAGES = {0: "Visit", 1: "View", 2: "Cart", 3: "Purchase"}
NEVER = 123  # value used for "never" in days_since_last_purchase / days_since_last_cart


def fmt_value(feature, v):
    """Turn a raw feature value into words a manager can read."""
    if feature == "furthest_stage":
        return STAGES.get(int(round(v)), str(v))
    if feature in ("days_since_last_purchase", "days_since_last_cart") and v >= NEVER - 0.5:
        return "never"
    if feature in ("cart_per_view", "user_cart_abandon_rate"):
        return f"{v * 100:.0f}%"
    if feature in ("total_spend", "avg_order_value", "avg_price_viewed"):
        return f"{v:,.2f}"
    if feature == "activity_trend":
        return f"{v:.1f}×"
    if feature in ("recency_days", "tenure_days", "days_since_last_purchase", "days_since_last_cart",
                   "avg_days_between_visits", "avg_session_minutes", "events_per_session"):
        return f"{v:.1f}"
    return f"{v:,.0f}"


def style():
    st.markdown(
        """<style>
        .block-container {padding-top: 2.2rem; max-width: 1150px;}
        div[data-testid="stMetricValue"] {font-size: 1.8rem;}
        .card {background:#FFFFFF; border:1px solid #E4E3DF; border-radius:12px; padding:16px 18px; height:100%;}
        .card .big {font-size:1.9rem; font-weight:600; margin:0 0 4px 0;}
        .card .small {font-size:0.92rem; color:#3A3A38; margin:0;}
        .badge {display:inline-block; padding:6px 12px; border-radius:8px; font-weight:500;}
        .box {border-radius:12px; padding:18px 20px; height:100%;}
        .box .n {font-size:2.3rem; font-weight:600; margin:2px 0 4px 0;}
        .box .t {font-size:0.95rem; font-weight:500; margin:0;}
        .box .s {font-size:0.9rem; margin:0;}
        </style>""",
        unsafe_allow_html=True,
    )


@st.cache_data
def load_csv(name, **kw):
    return pd.read_csv(os.path.join(DATA, name), **kw)


@st.cache_data
def load_json(name):
    with open(os.path.join(DATA, name)) as f:
        return json.load(f)


@st.cache_data
def load_test_users():
    return pd.read_parquet(os.path.join(DATA, "test_users.parquet"))


@st.cache_resource
def load_model(name):
    path = os.path.join(DATA, MODEL_FILES[name])
    if not os.path.exists(path):
        return None
    return joblib.load(path)


def features():
    return load_json("features_v2.json")["features_v2"]


def meta():
    return load_json("app_meta.json")


def explain(model_name, row):
    """Per-feature contributions for ONE customer (positive = towards buying).
    Returns (Series, method text) or (None, reason)."""
    bundle = load_model(model_name)
    if bundle is None:
        return None, "This model's file was too large to include, so only its score is shown."
    feats = bundle["features"]
    x = row[feats].astype("float64").to_frame().T
    m = bundle["model"]
    if model_name == "EBM":
        vals = np.asarray(m.eval_terms(x))[0]
        names = [" + ".join(LABELS.get(p.strip(), p.strip()) for p in t.split("&")) if "&" in t else t
                 for t in m.term_names_]
        return pd.Series(vals, index=names), "Exact contributions from the EBM model."
    if model_name == "LightGBM":
        vals = m.booster_.predict(x, pred_contrib=True)[0][:-1]
        return pd.Series(vals, index=feats), "SHAP contributions (LightGBM's built-in TreeSHAP)."
    if model_name == "Logistic Regression":
        scaled = m.named_steps["scale"].transform(m.named_steps["log"].transform(x))[0]
        vals = m.named_steps["model"].coef_[0] * scaled
        return pd.Series(vals, index=feats), "Exact contributions: model weight × the customer's (scaled) value."
    import shap  # only needed for Random Forest
    sv = shap.TreeExplainer(m).shap_values(x)
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    return pd.Series(sv[0], index=feats), "SHAP estimates for the Random Forest."


def month_label(m):
    return "All months" if m == "All" else pd.Period(m).strftime("%B %Y")
