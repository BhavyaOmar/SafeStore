"""
Flask Web Application: AI-Based Intelligent Food Packaging Material Recommendation System
Problem Statement ID: 26236 (Ministry of Food Processing Industries - MoFPI)
"""

import json
import os
from datetime import datetime
from pathlib import Path
import pandas as pd
from flask import Flask, render_template, request, jsonify, url_for, redirect

from ml.food_commodities import COMMODITIES_DB, CATEGORIES
from ml.materials_catalog import PACKAGING_SOLUTIONS
from ml.engine import recommend_packaging

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "dev-only-change-me")

PROJECT_ROOT = Path(__file__).resolve().parent

# Load data quality report if available
DATA_REPORT = []
report_file = PROJECT_ROOT / "clean_data" / "data_quality_report.csv"
if report_file.exists():
    try:
        DATA_REPORT = pd.read_csv(report_file).to_dict(orient="records")
    except Exception:
        DATA_REPORT = []


@app.route("/")
def index():
    default_commodity = "Potato Chips (Fried Crisps)"
    default_profile = COMMODITIES_DB.get(default_commodity, {})
    default_rec = recommend_packaging({
        "commodity_name": default_commodity,
        "category": default_profile.get("category", "Snacks & Confectionery"),
        "moisture_pct": default_profile.get("moisture_pct", 1.8),
        "fat_pct": default_profile.get("fat_pct", 34.0),
        "ph": default_profile.get("ph", 5.8),
        "respiration_class": default_profile.get("respiration_class", "None"),
        "respiration_rate_mg_co2_kg_h": default_profile.get("respiration_rate_mg_co2_kg_h", 0.0),
        "storage_type": default_profile.get("storage_type", "ambient"),
        "storage_temp_C": default_profile.get("storage_temp_C", 25.0),
        "rh_pct": default_profile.get("rh_pct", 65.0),
        "desired_shelf_life_days": default_profile.get("target_shelf_life_days", 180),
        "transport_condition": "Standard Logistics",
    })

    return render_template(
        "index.html",
        commodities=COMMODITIES_DB,
        categories=CATEGORIES,
        default_commodity=default_commodity,
        default_profile=default_profile,
        initial_recommendation=default_rec,
        materials=PACKAGING_SOLUTIONS,
        total_materials=len(PACKAGING_SOLUTIONS),
        report=DATA_REPORT,
    )


@app.route("/api/commodities")
def get_commodities():
    return jsonify({
        "status": "success",
        "categories": CATEGORIES,
        "commodities": COMMODITIES_DB,
    })


@app.route("/api/recommend", methods=["POST"])
def api_recommend():
    data = request.get_json() or request.form.to_dict()
    try:
        # Normalize types
        params = {
            "commodity_name": data.get("commodity_name", "Custom Commodity"),
            "category": data.get("category", "General Food"),
            "moisture_pct": float(data.get("moisture_pct", 10.0)),
            "fat_pct": float(data.get("fat_pct", 5.0)),
            "ph": float(data.get("ph", 6.0)),
            "respiration_class": data.get("respiration_class", "None"),
            "respiration_rate_mg_co2_kg_h": float(data.get("respiration_rate_mg_co2_kg_h", 0.0)),
            "storage_type": data.get("storage_type", "ambient"),
            "storage_temp_C": float(data.get("storage_temp_C", 25.0)),
            "rh_pct": float(data.get("rh_pct", 60.0)),
            "desired_shelf_life_days": int(data.get("desired_shelf_life_days", 30)),
            "transport_condition": data.get("transport_condition", "Standard Logistics"),
        }

        result = recommend_packaging(params)
        return jsonify({"status": "success", "data": result})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400


@app.route("/materials")
def materials():
    return redirect(url_for("index") + "#materials")


@app.route("/spec-sheet")
def spec_sheet():
    commodity = request.args.get("commodity", "Potato Chips (Fried Crisps)")
    profile = COMMODITIES_DB.get(commodity, {})
    
    # Generate recommendations for this commodity
    params = {
        "commodity_name": commodity,
        "category": profile.get("category", "Snacks & Confectionery"),
        "moisture_pct": float(request.args.get("moisture", profile.get("moisture_pct", 10.0))),
        "fat_pct": float(request.args.get("fat", profile.get("fat_pct", 5.0))),
        "ph": float(request.args.get("ph", profile.get("ph", 6.0))),
        "respiration_class": profile.get("respiration_class", "None"),
        "respiration_rate_mg_co2_kg_h": profile.get("respiration_rate_mg_co2_kg_h", 0.0),
        "storage_type": request.args.get("storage_type", profile.get("storage_type", "ambient")),
        "storage_temp_C": float(request.args.get("temp", profile.get("storage_temp_C", 25.0))),
        "rh_pct": float(request.args.get("rh", profile.get("rh_pct", 60.0))),
        "desired_shelf_life_days": int(request.args.get("shelf_life", profile.get("target_shelf_life_days", 180))),
        "transport_condition": request.args.get("transport", "Standard Logistics"),
    }
    rec = recommend_packaging(params)
    batch_id = f"MOFPI-FP-{datetime.now().strftime('%Y%m%d%H%M')}-{hash(commodity) % 10000:04d}"

    return render_template(
        "spec_sheet.html",
        rec=rec,
        batch_id=batch_id,
        current_time=datetime.now().strftime("%d-%b-%Y %H:%M UTC+05:30"),
    )


@app.route("/audit")
def audit():
    return redirect(url_for("index") + "#sources")


if __name__ == "__main__":
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "5000")),
            debug=os.environ.get("FLASK_DEBUG", "0") == "1")
