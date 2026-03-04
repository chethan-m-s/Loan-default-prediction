"""
predict.py — Model Loading & Prediction Pipeline
Loads all pre-trained .pkl files once at startup.
Handles both pre-loan and post-loan prediction modes.
"""

import os
import numpy as np
import pandas as pd
import joblib
import shap
import warnings
warnings.filterwarnings("ignore")

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
POSTLOAN_DIR = os.path.join(BASE_DIR, "models", "models_postloan")
PRELOAN_DIR  = os.path.join(BASE_DIR, "models", "models_preloan")

# ── Load Models at Module Import ─────────────────────────────────────────────
print("Loading pre-loan model...")
preloan_model = joblib.load(os.path.join(PRELOAN_DIR, "eligibility_lr.pkl"))
print("  ✅ Pre-loan eligibility model loaded.")

print("Loading post-loan models...")
raw_feature_columns   = joblib.load(os.path.join(POSTLOAN_DIR, "raw_feature_columns.pkl"))
preprocess_pipeline   = joblib.load(os.path.join(POSTLOAN_DIR, "preprocess_pipeline.pkl"))
selected_feat_indices = joblib.load(os.path.join(POSTLOAN_DIR, "selected_feature_indices.pkl"))
stacking_model        = joblib.load(os.path.join(POSTLOAN_DIR, "final_stacking_model.pkl"))
print("  ✅ Post-loan stacking ensemble loaded.")

# ── Risk Category Helper ─────────────────────────────────────────────────────
def _risk_category(prob: float) -> str:
    if prob < 0.35:
        return "Low Risk"
    elif prob < 0.65:
        return "Medium Risk"
    return "High Risk"


# ── Grade / Sub-Grade Inference from Interest Rate ───────────────────────────
def _infer_grade_subgrade(int_rate: float) -> tuple:
    """
    Approximate LendingClub grade from interest rate.
    Grade bands: A<8%, B<12%, C<16%, D<20%, E<24%, F<28%, G>=28%
    Sub-grade within band: split band into 5 equal parts (1=best, 5=worst).
    """
    bands = [(8, 'A'), (12, 'B'), (16, 'C'), (20, 'D'), (24, 'E'), (28, 'F'), (100, 'G')]
    grade, low = 'G', 28
    for upper, g in bands:
        low_bound = upper - 4
        if int_rate < upper:
            grade = g
            low = low_bound
            break
    # Sub-grade 1..5 within the 4%-wide band
    band_size = 4.0 / 5
    offset = max(0, int_rate - low)
    sub_num = min(5, int(offset / band_size) + 1)
    return grade, f"{grade}{sub_num}"


# ── sklearn-safe DataFrame builder ───────────────────────────────────────────
def _safe_df(record: dict) -> pd.DataFrame:
    """
    Build a one-row DataFrame that is sklearn-compatible.
    pandas 2.x creates StringDtype for string columns, which breaks sklearn pipelines.
    This helper creates explicit numpy object arrays for string values.
    """
    data = {}
    for k, v in record.items():
        if isinstance(v, str):
            data[k] = np.array([v], dtype=object)
        elif isinstance(v, bool):
            data[k] = np.array([v], dtype=object)
        else:
            data[k] = np.array([v], dtype=np.float64)
    return pd.DataFrame(data)


# ── Pre-Loan Prediction ──────────────────────────────────────────────────────
def predict_preloan(input_dict: dict) -> dict:
    """
    Predict loan eligibility using the pre-trained Logistic Regression pipeline.
    Accepts 12 user-facing fields; auto-infers grade & sub_grade from int_rate.
    """
    # Auto-derive grade and sub_grade from interest rate
    int_rate = float(input_dict.get('int_rate', 12.0))
    grade, sub_grade = _infer_grade_subgrade(int_rate)

    # Build full feature dict (14 fields the LR model expects)
    record = {
        'loan_amnt':           float(input_dict['loan_amnt']),
        'term':                str(input_dict['term']),
        'int_rate':            int_rate,
        'installment':         float(input_dict['installment']),
        'grade':               grade,
        'sub_grade':           sub_grade,
        'emp_length':          str(input_dict.get('emp_length', '< 1 year')),
        'home_ownership':      str(input_dict['home_ownership']),
        'annual_inc':          float(input_dict['annual_inc']),
        'verification_status': str(input_dict.get('verification_status', 'Not Verified')),
        'purpose':             str(input_dict.get('purpose', 'other')),
        'dti':                 float(input_dict['dti']),
        'fico_range_low':      float(input_dict['fico_range_low']),
        'fico_range_high':     float(input_dict['fico_range_high']),
    }

    # Use helper to avoid pandas 2.x StringDtype incompatibility with sklearn
    df = _safe_df(record)

    # The LR pipeline handles its own preprocessing
    prob = float(preloan_model.predict_proba(df)[0][1])
    risk = _risk_category(prob)

    # SHAP on the LR model (linear explainer)
    shap_values = []
    try:
        if hasattr(preloan_model, 'named_steps'):
            clf = preloan_model.named_steps[list(preloan_model.named_steps.keys())[-1]]
            transformed = preloan_model[:-1].transform(df)
            
            try:
                feature_names = list(preloan_model[:-1].get_feature_names_out())
            except Exception:
                feature_names = [f"Feature {i}" for i in range(transformed.shape[1])]
                
            bg = np.zeros(transformed.shape)
            explainer = shap.LinearExplainer(clf, bg, feature_perturbation='interventional')
            sv = explainer.shap_values(transformed)
            if isinstance(sv, list):
                sv = sv[1]
            shap_values = _top_shap(sv[0], feature_names)
    except Exception as e:
        print(f'  ⚠️  SHAP pre-loan skipped: {e}')
        shap_values = []

    # Expose inferred grade in result (informational)
    return {
        'probability':   round(prob, 4),
        'risk_category': risk,
        'shap_values':   shap_values,
        'inferred_grade': f'{grade} ({sub_grade})',
    }


# ── Column Type Metadata (extracted from pipeline) ───────────────────────────
# These are the column groups as defined in the ColumnTransformer
def _get_numeric_cols():
    if hasattr(preprocess_pipeline, "transformers"):
        for name, trans, feats in preprocess_pipeline.transformers:
            if "num" in name.lower() or "standard" in type(trans).__name__.lower():
                if hasattr(feats, "tolist"):
                    return feats.tolist()
                return list(feats)
    return []

def _get_categorical_cols():
    if hasattr(preprocess_pipeline, "transformers"):
        for name, trans, feats in preprocess_pipeline.transformers:
            if "cat" in name.lower() or "onehot" in type(trans).__name__.lower():
                if hasattr(feats, "tolist"):
                    return feats.tolist()
                return list(feats)
    return []

# Cache at module level
_num_cols = _get_numeric_cols()
_cat_cols = _get_categorical_cols()
print(f"  📊 Numeric columns: {len(_num_cols)}, Categorical columns: {len(_cat_cols)}")


# ── Post-Loan Prediction ─────────────────────────────────────────────────────
def predict_postloan(input_dict: dict) -> dict:
    """
    Full post-loan pipeline:
      raw dict → align columns → fill NaN → preprocess → select 76 features → stacking model
    """
    # Auto-derive grade and sub_grade from interest rate
    int_rate = float(input_dict.get('int_rate', 12.0))
    grade, sub_grade = _infer_grade_subgrade(int_rate)
    input_dict['grade'] = grade
    input_dict['sub_grade'] = sub_grade

    # 1. Align to raw feature columns
    df_raw = pd.DataFrame([input_dict])
    df_aligned = df_raw.reindex(columns=raw_feature_columns, fill_value=np.nan)

    # 2. Fill NaN values to prevent pipeline failure
    #    - Numeric: fill with 0 (median imputation would be ideal but we don't have training stats)
    #    - Categorical: fill with 'missing' (OHE was trained to handle unseen values)
    for col in _num_cols:
        if col in df_aligned.columns:
            df_aligned[col] = pd.to_numeric(df_aligned[col], errors='coerce').fillna(0.0)

    # 2.1 Apply logic-based safe defaults to prevent massive predictive bias for missing post-loan metrics
    if 'last_fico_range_low' in df_aligned.columns and 'fico_range_low' in df_aligned.columns:
        df_aligned.loc[df_aligned['last_fico_range_low'] == 0.0, 'last_fico_range_low'] = df_aligned['fico_range_low']
    if 'last_fico_range_high' in df_aligned.columns and 'fico_range_high' in df_aligned.columns:
        df_aligned.loc[df_aligned['last_fico_range_high'] == 0.0, 'last_fico_range_high'] = df_aligned['fico_range_high']
    if 'pct_tl_nvr_dlq' in df_aligned.columns:
        df_aligned.loc[df_aligned['pct_tl_nvr_dlq'] == 0.0, 'pct_tl_nvr_dlq'] = 100.0
    if 'mo_sin_old_il_acct' in df_aligned.columns:
        df_aligned.loc[df_aligned['mo_sin_old_il_acct'] == 0.0, 'mo_sin_old_il_acct'] = 120.0
    if 'mo_sin_old_rev_tl_op' in df_aligned.columns:
        df_aligned.loc[df_aligned['mo_sin_old_rev_tl_op'] == 0.0, 'mo_sin_old_rev_tl_op'] = 120.0

    for col in _cat_cols:
        if col in df_aligned.columns:
            df_aligned[col] = df_aligned[col].fillna("missing")

    # 3. Preprocess (scaling + encoding)
    X_preprocessed = preprocess_pipeline.transform(df_aligned)

    # 4. Select 76 features
    X_selected = X_preprocessed[:, selected_feat_indices]

    # 5. Predict with stacking ensemble
    prob = float(stacking_model.predict_proba(X_selected)[0][1])
    risk = _risk_category(prob)

    # 6. SHAP — use XGBoost base estimator
    shap_values = _compute_shap_postloan(X_selected)

    return {"probability": round(prob, 4), "risk_category": risk, "shap_values": shap_values}


def _compute_shap_postloan(X_selected: np.ndarray) -> list:
    """Extract XGBoost from the stacking ensemble and compute SHAP values."""
    try:
        xgb_model = None

        # Locate the XGBoost estimator in the stacking ensemble
        if hasattr(stacking_model, "estimators_"):
            for est in stacking_model.estimators_:
                name = type(est).__name__.lower()
                if "xgb" in name or "gradient" in name:
                    xgb_model = est
                    break

        if xgb_model is None:
            # Try named estimators
            if hasattr(stacking_model, "named_estimators_"):
                for k, v in stacking_model.named_estimators_.items():
                    if "xgb" in k.lower() or "xgb" in type(v).__name__.lower():
                        xgb_model = v
                        break

        if xgb_model is None:
            return []

        explainer = shap.TreeExplainer(xgb_model)
        sv = explainer.shap_values(X_selected)
        if isinstance(sv, list):
            sv = sv[1]

        # Feature names: use selected indices as labels
        feature_names = [f"Feature {i}" for i in selected_feat_indices]

        # Try to get proper names from pipeline
        try:
            transformed_names = _get_postloan_feature_names()
            if transformed_names and len(transformed_names) >= max(selected_feat_indices) + 1:
                feature_names = [transformed_names[i] for i in selected_feat_indices]
        except Exception:
            pass

        return _top_shap(sv[0], feature_names)

    except Exception as e:
        print(f"  ⚠️  SHAP post-loan skipped: {e}")
        return []


def _get_postloan_feature_names() -> list:
    """Attempt to extract feature names from the preprocessing pipeline."""
    try:
        if hasattr(preprocess_pipeline, "get_feature_names_out"):
            return list(preprocess_pipeline.get_feature_names_out())
        if hasattr(preprocess_pipeline, "named_steps"):
            last_step = list(preprocess_pipeline.named_steps.values())[-1]
            if hasattr(last_step, "get_feature_names_out"):
                return list(last_step.get_feature_names_out())
    except Exception:
        pass
    return []


def _top_shap(shap_vals: np.ndarray, feature_names: list, n: int = 10) -> list:
    """Return top-N SHAP contributions sorted by absolute value."""
    pairs = list(zip(feature_names, shap_vals.tolist()))
    pairs.sort(key=lambda x: abs(x[1]), reverse=True)
    return [{"feature": f, "value": round(v, 6)} for f, v in pairs[:n]]
