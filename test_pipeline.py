"""
test_pipeline.py — Model Sanity Check
Run this before starting the Flask server to verify all models load correctly.
Usage: python test_pipeline.py
"""

import numpy as np
import pandas as pd

print("\n" + "="*60)
print("  Loan Default Prediction — Pipeline Sanity Check")
print("="*60 + "\n")

# ── Step 1: Pre-loan model ────────────────────────────────────────────────────
print("1. Testing Pre-Loan (Eligibility) Model...")
try:
    import predict as p

    sample_preloan = {
        "loan_amnt": 15000.0,
        "term": "36 months",
        "int_rate": 13.5,
        "installment": 510.0,
        "home_ownership": "RENT",
        "annual_inc": 60000.0,
        "dti": 18.5,
        "fico_range_low": 690.0,
        "fico_range_high": 694.0,
    }

    result = p.predict_preloan(sample_preloan)
    print(f"   ✅ Probability : {result['probability']}")
    print(f"   ✅ Risk        : {result['risk_category']}")
    print(f"   ✅ SHAP values : {len(result['shap_values'])} features returned")
except Exception as e:
    print(f"   ❌ Error: {e}")

print()

# ── Step 2: Post-loan model ───────────────────────────────────────────────────
print("2. Testing Post-Loan (Default Monitoring) Model...")
try:
    sample_postloan = {
        "loan_amnt": 15000.0,
        "term": "36 months",
        "int_rate": 13.5,
        "installment": 510.0,
        "grade": "B",
        "sub_grade": "B2",
        "home_ownership": "RENT",
        "annual_inc": 60000.0,
        "verification_status": "Verified",
        "purpose": "credit_card",
        "dti": 18.5,
        "fico_range_low": 690.0,
        "fico_range_high": 694.0,
    }

    result = p.predict_postloan(sample_postloan)
    print(f"   ✅ Probability : {result['probability']}")
    print(f"   ✅ Risk        : {result['risk_category']}")
    print(f"   ✅ SHAP values : {len(result['shap_values'])} features returned")
except Exception as e:
    print(f"   ❌ Error: {e}")

print()
print("="*60)
print("  Sanity check complete.")
print("="*60 + "\n")
