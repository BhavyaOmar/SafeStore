"""
MoFPI Intelligent Packaging Recommendation Engine
Implements barrier threshold modeling, shelf-life kinetics, MAP gas specification,
and multi-criteria ranking for Indian Food Commodities.
"""

import math
from typing import Dict, Any, List
from ml.food_commodities import COMMODITIES_DB
from ml.materials_catalog import PACKAGING_SOLUTIONS

# NOTE (audit): an earlier version imported ml.predictor here but never called it, so no ML prediction
# ever reached the app.  The import was removed to avoid implying otherwise.  See docs/ENGINE_PROVENANCE.md.

# Every output of this engine falls in one of three classes.  Interviewers (and users) should be able
# to tell them apart:
#   RULE      - hand-written rule / threshold / weight, not fitted to data and not experimentally validated
#   LOOKUP    - value copied from a hand-curated table (ml/materials_catalog.py, ml/food_commodities.py)
#   (no output of this module is an ML prediction or a first-principles physical calculation)
PROVENANCE = {
    "barrier_requirements": "RULE - threshold bands chosen by hand from moisture/fat/respiration/shelf-life",
    "material_otr_wvtr_thickness": "LOOKUP - typical catalog values; source and test conditions not cited in repo",
    "barrier_score": "RULE - ratio of allowed to catalog barrier, capped at 1, weighted 45 points",
    "mechanical_score": "RULE - lookup on puncture-resistance label x transport label, 20 points",
    "seal_score": "RULE - lookup on sealability label, 15 points",
    "sustainability_score": "RULE - lookup on recyclability grade, 20 points",
    "predicted_shelf_life_days": "RULE - target days x capped barrier ratio (or fixed base days x multiplier for produce); "
                                 "NOT a kinetic model and NOT validated",
    "map_specifications": "LOOKUP - gas mixes from commodity table / category defaults",
    "ranking": "RULE - sum of the four scores above; weights are arbitrary, not tuned or validated",
}
DISCLAIMER = ("Decision-support heuristic. Numbers are rule-based estimates, not experimental measurements or "
              "validated predictions. Confirm with shelf-life and barrier testing before commercial use.")


def calculate_barrier_requirements(params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Computes required barrier properties (Max OTR, Max WVTR, Gas Ratio)
    based on food physical/chemical properties and storage conditions.
    """
    moisture = float(params.get("moisture_pct", 10.0))
    fat = float(params.get("fat_pct", 5.0))
    respiration_class = params.get("respiration_class", "None")
    resp_rate = float(params.get("respiration_rate_mg_co2_kg_h", 0.0))
    shelf_life_days = float(params.get("desired_shelf_life_days", 30))
    temp_c = float(params.get("storage_temp_C", 25.0))
    storage_type = params.get("storage_type", "ambient")
    is_fresh_produce = respiration_class not in ["None", "none", ""] and resp_rate > 2.0

    # 1. WVTR Requirement
    if moisture < 5.0:
        # Extremely crisp/dry food (chips, biscuits, milk powder) - rapid moisture pickup ruins product
        max_wvtr = 1.0 if shelf_life_days > 90 else 2.5
    elif moisture < 15.0:
        # Flour, pulses, dry spices
        max_wvtr = 3.0 if shelf_life_days > 90 else 5.0
    elif is_fresh_produce:
        # Respiring fresh fruit/veg - needs controlled water vapor transmission to prevent condensation mold
        max_wvtr = 50.0  # Breathable / high moisture vapor escape
    elif storage_type == "frozen":
        # Prevent freezer burn
        max_wvtr = 2.0
    else:
        # Fresh meats, paneer, bread (medium to high moisture)
        max_wvtr = 8.0

    # 2. OTR Requirement
    if is_fresh_produce:
        # Crucial: Fresh produce MUST breathe to avoid anaerobic rot (alcohol taint)
        # Scaled with respiration rate
        if resp_rate > 50.0:
            target_otr_min = 15000.0
            target_otr_max = 45000.0
        elif resp_rate > 20.0:
            target_otr_min = 8000.0
            target_otr_max = 25000.0
        else:
            target_otr_min = 2500.0
            target_otr_max = 12000.0
        max_otr = target_otr_max
    else:
        target_otr_min = 0.0
        if fat > 25.0 or shelf_life_days > 180:
            # High lipid content -> rapid rancidity
            max_otr = 1.0 if shelf_life_days > 120 else 5.0
        elif fat > 10.0 or shelf_life_days > 60:
            max_otr = 15.0
        elif params.get("category") == "Meat & Poultry":
            max_otr = 2.0  # High barrier to prevent spoilage and maintain MAP
        elif params.get("category") == "Dairy":
            max_otr = 5.0
        else:
            max_otr = 50.0

    # 3. Gas Permeability Ratio (beta = P_CO2 / P_O2)
    # Typical films are 3 to 5. Micro-perforations are ~1.0
    recommended_beta = 1.0 if is_fresh_produce else 3.5

    return {
        "max_allowable_otr": round(max_otr, 2),
        "min_required_otr": round(target_otr_min, 2) if is_fresh_produce else 0.0,
        "max_allowable_wvtr": round(max_wvtr, 2),
        "is_fresh_produce": is_fresh_produce,
        "recommended_beta": recommended_beta,
    }


def predict_shelf_life(material: Dict[str, Any], params: Dict[str, Any], barrier_reqs: Dict[str, Any]) -> int:
    """
    HEURISTIC shelf-life estimate (days): target days scaled by the ratio of allowed to catalog barrier.
    Despite earlier wording this is not a kinetic model (no Fick/Arrhenius/Q10 terms) and is unvalidated.
    """
    target_days = int(params.get("desired_shelf_life_days", 30))
    moisture = float(params.get("moisture_pct", 10.0))
    fat = float(params.get("fat_pct", 5.0))
    is_fresh = barrier_reqs["is_fresh_produce"]
    temp_c = float(params.get("storage_temp_C", 25.0))

    mat_otr = material["typical_otr"]
    mat_wvtr = material["typical_wvtr"]

    if is_fresh:
        # Fresh produce shelf life is constrained by respiration & ripening
        base_days = 7 if temp_c > 15 else 21
        if material.get("is_breathable"):
            multiplier = 2.2  # MAP / breathable film doubles shelf life
        elif mat_otr < 500:
            multiplier = 0.4  # Suffocation due to zero oxygen
        else:
            multiplier = 1.0
        achievable = int(base_days * multiplier)
    else:
        # Processed or dry food
        # Moisture limiting life:
        wvtr_factor = max(0.05, barrier_reqs["max_allowable_wvtr"] / max(0.01, mat_wvtr))
        # Oxygen limiting life:
        otr_factor = max(0.05, barrier_reqs["max_allowable_otr"] / max(0.01, mat_otr))

        limiting_factor = min(wvtr_factor, otr_factor)
        achievable = int(target_days * min(1.8, max(0.1, limiting_factor)))

    return max(2, min(730, achievable))


def evaluate_material(material: Dict[str, Any], params: Dict[str, Any], barrier_reqs: Dict[str, Any]) -> Dict[str, Any]:
    """
    Evaluates and scores a candidate packaging solution against food requirements.
    """
    mat_otr = material["typical_otr"]
    mat_wvtr = material["typical_wvtr"]
    is_fresh = barrier_reqs["is_fresh_produce"]
    transport = params.get("transport_condition", "Standard Logistics")

    # 1. Barrier Fit Score (0 - 45 pts)
    if is_fresh:
        if material.get("is_breathable"):
            # Produces need high breathability
            barrier_score = 42.0
        elif mat_otr < 500:
            # Danger: Anaerobic fermentation!
            barrier_score = 5.0
        else:
            barrier_score = 25.0
    else:
        # Lower OTR & WVTR is better (up to max allowable)
        wvtr_compliance = min(1.0, barrier_reqs["max_allowable_wvtr"] / max(0.001, mat_wvtr))
        otr_compliance = min(1.0, barrier_reqs["max_allowable_otr"] / max(0.001, mat_otr))
        barrier_score = (wvtr_compliance * 22.5) + (otr_compliance * 22.5)

    # 2. Mechanical Suitability (0 - 20 pts)
    mech_score = 15.0
    if "Rough" in transport or "High vibration" in transport:
        if material["puncture_resistance"] in ["High (70 N)", "Very High (85 N)", "Very High (90 N)"]:
            mech_score = 20.0
        elif material["puncture_resistance"] == "Moderate (45 N)":
            mech_score = 10.0
        else:
            mech_score = 8.0
    elif "Export" in transport:
        if "Laminate" in material["type"] or "Barrier" in material["type"]:
            mech_score = 20.0
        else:
            mech_score = 12.0
    else:
        mech_score = 18.0

    # 3. Sealability & Hermetic Integrity (0 - 15 pts)
    seal_score = 13.0
    if "Excellent" in material["sealability"]:
        seal_score = 15.0
    elif "Good" in material["sealability"]:
        seal_score = 13.0
    else:
        seal_score = 9.0

    # 4. Sustainability & Eco-Score (0 - 20 pts)
    sustain_grade = material.get("recyclability_grade", "C")
    if "A+" in sustain_grade or "Compostable" in sustain_grade:
        sustain_score = 20.0
    elif "A" in sustain_grade:
        sustain_score = 18.0
    elif "B" in sustain_grade:
        sustain_score = 14.0
    elif "C" in sustain_grade:
        sustain_score = 10.0
    else:
        sustain_score = 6.0

    total_score = round(barrier_score + mech_score + seal_score + sustain_score, 1)
    predicted_shelf_life = predict_shelf_life(material, params, barrier_reqs)

    return {
        "material": material,
        "total_score": total_score,
        "barrier_score": round(barrier_score, 1),
        "mechanical_score": round(mech_score, 1),
        "seal_score": round(seal_score, 1),
        "sustainability_score": round(sustain_score, 1),
        "predicted_shelf_life_days": predicted_shelf_life,
    }


def recommend_packaging(params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Main recommendation pipeline returning top primary, eco-friendly, and cost-effective solutions,
    plus MAP gas specifications, barrier comparisons, and MoFPI compliance notes.
    """
    commodity_name = params.get("commodity_name", "Custom Commodity")
    food_ref = COMMODITIES_DB.get(commodity_name, {})

    # Calculate Barrier Thresholds
    barrier_reqs = calculate_barrier_requirements(params)

    # Evaluate all candidate solutions
    evaluated = [evaluate_material(mat, params, barrier_reqs) for mat in PACKAGING_SOLUTIONS]

    # Sort by total score
    evaluated.sort(key=lambda x: x["total_score"], reverse=True)

    # 1. Best Primary Recommendation (Highest overall performance)
    primary = evaluated[0]

    # 2. Best Eco-Friendly / Bio-Based Solution
    eco_candidates = [
        e for e in evaluated
        if "Compostable" in e["material"]["recyclability_grade"]
        or "A+" in e["material"]["recyclability_grade"]
        or "Bio" in e["material"]["type"]
        or e["material"]["id"] in ["circular_monope_barrier", "kraft_pla_barrier", "pla_biofilm", "chitosan_cellulose_film"]
    ]
    eco_friendly = eco_candidates[0] if eco_candidates else evaluated[1]

    # 3. Best Economical / MSME Farmer Option
    cost_candidates = [
        e for e in evaluated
        if e["material"]["cost_tier"] == "Economical"
        and e["total_score"] >= 45.0
    ]
    economical = cost_candidates[0] if cost_candidates else evaluated[-1]

    # Determine MAP Gas Specification
    map_recommended = params.get("map_recommended", food_ref.get("map_recommended", False))
    if barrier_reqs["is_fresh_produce"]:
        map_recommended = True
        map_specs = {
            "is_applicable": True,
            "o2_pct": food_ref.get("map_o2_pct", 5.0),
            "co2_pct": food_ref.get("map_co2_pct", 5.0),
            "n2_pct": food_ref.get("map_n2_pct", 90.0),
            "mechanism": "Equilibrium Modified Atmosphere Packaging (EMAP)",
            "purpose": "Retards respiration without causing anaerobic fermentation and ethanol off-flavor.",
            "headspace_ratio": "Gas to product ratio: 1.5 : 1 (vol/vol)",
            "special_requirement": "Anti-fog additive recommended to prevent condensation fog droplets.",
        }
    elif params.get("category") in ["Snacks & Confectionery", "Spices & Beverages"]:
        map_specs = {
            "is_applicable": True,
            "o2_pct": food_ref.get("map_o2_pct", 0.5),
            "co2_pct": food_ref.get("map_co2_pct", 0.0),
            "n2_pct": food_ref.get("map_n2_pct", 99.5),
            "mechanism": "Nitrogen Gas Flushing (<0.8% residual Oxygen)",
            "purpose": "Prevents oxidative lipid rancidity, hexanal creation, and provides cushion against mechanical crushing.",
            "headspace_ratio": "Headspace cushion: 60% gas / 40% product volume",
            "special_requirement": "High light/UV barrier metallized foil required.",
        }
    elif params.get("category") in ["Meat & Poultry", "Dairy"]:
        map_specs = {
            "is_applicable": True,
            "o2_pct": food_ref.get("map_o2_pct", 60.0 if "Meat" in params.get("category", "") else 0.0),
            "co2_pct": food_ref.get("map_co2_pct", 30.0),
            "n2_pct": food_ref.get("map_n2_pct", 10.0 if "Meat" in params.get("category", "") else 70.0),
            "mechanism": "High CO2 Bacteriostatic MAP / High O2 Red Meat Blooming",
            "purpose": "CO2 inhibits aerobic spoilage bacteria (Pseudomonas); O2 maintains red oxymyoglobin pigment.",
            "headspace_ratio": "Gas volume equal to twice product volume (2 : 1)",
            "special_requirement": "Hermetic seal integrity testing with zero leak tolerance.",
        }
    else:
        map_specs = {
            "is_applicable": False,
            "o2_pct": 20.9,
            "co2_pct": 0.04,
            "n2_pct": 78.0,
            "mechanism": "Atmospheric Air Packing with moisture-tight seal",
            "purpose": "Standard ambient packaging sufficient for commodity profile.",
            "headspace_ratio": "Standard seal",
            "special_requirement": "Pest & insect-proof tight thermal seal.",
        }

    return {
        "methodology": {"provenance": PROVENANCE, "disclaimer": DISCLAIMER, "uses_ml_model": False},
        "commodity": commodity_name,
        "input_parameters": params,
        "barrier_requirements": barrier_reqs,
        "map_specifications": map_specs,
        "primary_recommendation": primary,
        "eco_recommendation": eco_friendly,
        "economical_recommendation": economical,
        "all_ranked_solutions": evaluated[:6],
    }
