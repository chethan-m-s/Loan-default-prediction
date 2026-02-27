"""
app.py — Flask Application Entry Point
Provides REST API for loan default prediction (pre-loan + post-loan).
"""

import json
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS

from database import init_db, SessionLocal
from db_models import Prediction
import predict as pred_service

app = Flask(__name__)
CORS(app)

# Initialise DB on startup
init_db()
print("✅ Database initialised.")

# ── Helpers ──────────────────────────────────────────────────────────────────

def _save_prediction(mode: str, input_dict: dict, result: dict):
    db = SessionLocal()
    try:
        record = Prediction(
            mode=mode,
            input_json=json.dumps(input_dict),
            probability=result["probability"],
            risk_category=result["risk_category"],
        )
        db.add(record)
        db.commit()
    except Exception as e:
        db.rollback()
        print(f"  ⚠️  DB save error: {e}")
    finally:
        db.close()


PRE_LOAN_REQUIRED = [
    "loan_amnt", "term", "int_rate", "installment",
    "grade", "sub_grade", "emp_length", "home_ownership",
    "annual_inc", "verification_status", "purpose",
    "dti", "fico_range_low", "fico_range_high"
]

POST_LOAN_REQUIRED = [
    "loan_amnt", "term", "int_rate", "installment",
    "grade", "sub_grade", "home_ownership",
    "annual_inc", "verification_status", "purpose",
    "dti", "fico_range_low", "fico_range_high"
]


def _validate(data: dict, required: list):
    missing = [f for f in required if f not in data or data[f] in ("", None)]
    return missing


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/predict/preloan", methods=["POST"])
def predict_preloan():
    data = request.get_json(force=True)
    if not data:
        return jsonify({"error": "No input data provided"}), 400

    missing = _validate(data, PRE_LOAN_REQUIRED)
    if missing:
        return jsonify({"error": f"Missing fields: {', '.join(missing)}"}), 422

    try:
        # Cast numeric fields
        for f in ["loan_amnt", "int_rate", "installment", "annual_inc", "dti"]:
            if f in data:
                data[f] = float(data[f])

        result = pred_service.predict_preloan(data)
        _save_prediction("preloan", data, result)
        return jsonify(result), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/predict/postloan", methods=["POST"])
def predict_postloan():
    data = request.get_json(force=True)
    if not data:
        return jsonify({"error": "No input data provided"}), 400

    missing = _validate(data, POST_LOAN_REQUIRED)
    if missing:
        return jsonify({"error": f"Missing fields: {', '.join(missing)}"}), 422

    try:
        # Cast numeric fields
        for f in ["loan_amnt", "int_rate", "installment", "annual_inc",
                  "dti", "fico_range_low", "fico_range_high"]:
            if f in data:
                data[f] = float(data[f])

        result = pred_service.predict_postloan(data)
        _save_prediction("postloan", data, result)
        return jsonify(result), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/history", methods=["GET"])
def history():
    db = SessionLocal()
    try:
        records = (
            db.query(Prediction)
            .order_by(Prediction.created_at.desc())
            .limit(20)
            .all()
        )
        return jsonify([r.to_dict() for r in records]), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        db.close()


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n🚀 Starting Loan Default Prediction API...")
    app.run(debug=True, port=5000)
