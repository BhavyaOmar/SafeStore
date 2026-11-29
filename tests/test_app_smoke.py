import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import app

PAYLOAD = dict(commodity_name="Potato Chips (Fried Crisps)", category="Snacks & Confectionery", moisture_pct=1.8,
               fat_pct=34, ph=5.8, respiration_class="None", respiration_rate_mg_co2_kg_h=0,
               storage_type="ambient", storage_temp_C=25, rh_pct=65, desired_shelf_life_days=180,
               transport_condition="Standard Logistics")


def test_pages_render():
    c = app.test_client()
    for url in ("/", "/spec-sheet", "/api/commodities"):
        assert c.get(url).status_code == 200, url


def test_recommend_api_declares_it_uses_no_ml_and_labels_provenance():
    r = app.test_client().post("/api/recommend", json=PAYLOAD)
    d = r.get_json()["data"]
    assert r.status_code == 200 and d["methodology"]["uses_ml_model"] is False
    assert "predicted_shelf_life_days" in d["methodology"]["provenance"]


def test_bad_input_is_a_400_not_a_crash():
    r = app.test_client().post("/api/recommend", json={**PAYLOAD, "moisture_pct": "abc"})
    assert r.status_code == 400


def test_data_report_now_loads():
    import app as m
    assert len(m.DATA_REPORT) > 0
