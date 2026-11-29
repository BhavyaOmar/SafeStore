# SafeStore / SafeStore-AI
### Food-packaging decision-support prototype + an audited ML investigation

**MoFPI | Smart India Hackathon | Problem Statement 26236**

### [Live Demo](https://safestore-dd2d.onrender.com/)

## Status in one table (please read before citing any number)

| Part | What it is | Evidence |
|---|---|---|
| Web app (`app.py`, `ml/engine.py`) | **Rule-based** recommender over 12 catalog structures and 21+ commodities | Heuristic, not experimentally validated. **Does not call any ML model.** |
| WVTR estimator (`ml/predictor_v2.py`) | Ridge regression, 71 rows / 16 papers | Nested paper-held-out MAE ≈ 1.0 log10 (≈ one order of magnitude). Experimental; not wired into the app. |
| OTR estimate | Physics-only baseline (`P/thickness`) | No ML model beat it. |
| Legacy v1 (`ml/predictor.py`, `ml/recommender.py`) | Random Forest pickles | Never validated on unseen papers; need scikit-learn 1.6.0. |

Full investigation: [`reports/INVESTIGATION_REPORT.md`](reports/INVESTIGATION_REPORT.md) · model card: [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) ·
what is science vs heuristic vs ML: [`docs/ENGINE_PROVENANCE.md`](docs/ENGINE_PROVENANCE.md) · interview notes: [`docs/INTERVIEW_TALKING_POINTS.md`](docs/INTERVIEW_TALKING_POINTS.md).

## Reproduce
```bash
pip install -r requirements.txt            # app
python app.py                              # http://127.0.0.1:5000  (FLASK_DEBUG=1, SECRET_KEY, HOST, PORT via env)
pip install -r requirements-experiments.txt
bash run_all_experiments.sh                # experiments + 20 tests
```

```python
from ml.predictor_v2 import predict_barrier_v2
predict_barrier_v2("polylactic acid", "individual", "none", thickness_um=50, temperature_C=23, RH_pct=50)
```

## Project structure (new/changed items marked *)
```
app.py *                 Flask app (pandas import fixed, env-based secret/debug)
ml/engine.py *           rule-based engine, now emits methodology/provenance
ml/predictor_v2.py *     honest JSON-model estimators with intervals
ml/features.py *         row-wise feature construction (shared by training and inference)
ml/predictor.py, recommender.py   legacy v1, documented limits
models/v2/ *             wvtr_ridge_v2.json, otr_baseline_v2.json
experiments/ *           01..06 reproducible phases
results/, reports/ *     CSVs, figures, INVESTIGATION_REPORT.md
tests/ *                 leakage guards, predictor, app smoke tests
docs/ *                  model card, provenance, interview notes
```

---
## Original project overview
## 📌 Overview
Different food commodities require tailored packaging materials depending on their physical, chemical, and biological properties. Improper packaging causes moisture absorption, oxidation, microbial decay, and severe post-harvest food loss.

**SafeStore (SafeStore-AI)** is an intelligent decision-support platform designed for Indian food processors, farmers, startups, and researchers. It automatically analyzes food attributes (moisture, lipid content, pH, respiration kinetics) and storage conditions (ambient, chilled, frozen, humidity, transit stress) to recommend:
1. **Optimal Commercial Packaging & Multi-Layer Laminates** (with OTR, WVTR, thickness, sealability, and puncture specs).
2. **Eco-Friendly / Bio-Based Alternatives** (PLA, cellulose, kraft laminates with carbon footprint metrics).
3. **Cost-Optimized / Local Farmer Choices** (Affordable, locally accessible mono-materials).
4. **Modified Atmosphere Packaging (MAP) Gas Composition** ($O_2, CO_2, N_2$) and Equilibrium MAP (EMAP) breathability for fresh produce.
5. **Printable MoFPI Packaging Specification Certificate** and **QR-based Digital Traceability**.

---

## 🚀 Key Features
- **21+ Indian Commodity Profiles:** Covering Fresh Fruits, Fresh Vegetables, Dairy, Bakery, Meat/Poultry, Grains, and Spices.
- **Barrier Requirements Engine:** Dynamic threshold calculation for Oxygen Transmission Rate (ASTM D3985) and Water Vapor Transmission Rate (ASTM F1249).
- **Modified Atmosphere Packaging (MAP) Engine:** Calculates optimal gas flush mixtures ($O_2, CO_2, N_2$) and headspace ratios.
- **Micro-perforated & Breathable Film Matching:** Prevents anaerobic fermentation in respiring commodities like mushrooms, strawberries, and tomatoes.
- **Multi-layer Laminate Engineering:** Specifies layer structures (e.g., PET/Alu/PE, BOPP/Met-BOPP/PE, EVOH/PA/PE).
- **Sustainability & Circular Economy:** Recyclability grading (A+ to D), industrial compostability flags, and estimated carbon savings.
- **Official Specification Sheet (PDF-Ready):** Formatted MoFPI engineering data sheet with batch IDs and scannable QR verification.

---

## 🛠️ Project Structure
```
food-packing/
├── app.py                      # Flask web application & REST APIs
├── ml/
│   ├── food_commodities.py     # 21+ Indian commodity catalog & sensitivities
│   ├── materials_catalog.py    # Database of monolayers, barrier laminates & bio-films
│   ├── engine.py               # Recommendation logic, MAP engine & multi-criteria scoring
│   ├── predictor.py            # ML pipeline for OTR & WVTR regression
│   └── recommender.py          # Legacy filtering module
├── templates/
│   ├── base.html               # MoFPI branding & navigation layout
│   ├── index.html              # Main interactive recommendation dashboard
│   ├── spec_sheet.html         # Printable MoFPI Packaging Specification Certificate
│   ├── materials.html          # Interactive packaging materials catalog
│   └── audit.html              # Research dataset audit & ML validation report
├── static/
│   ├── css/style.css           # Modern responsive design
│   └── js/main.js              # Real-time autofill, AJAX & QR generator
├── clean_data/                 # Cleaned TRANSMAT scientific datasets
├── models/                     # Trained ML models (OTR & WVTR pipelines)
├── data/                       # Research papers and literature references
├── requirements.txt            # Python dependencies
└── README.md                   # Project documentation
```

---

## 💻 Installation & Quickstart

### Clone the Repository (original instructions)
```bash
git clone https://github.com/BhavyaOmar/SafeStore.git
cd SafeStore
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Web Application
```bash
python app.py
```
Open **`http://127.0.0.1:5000`** in your browser.

---

## 🧪 Scientific Foundation & Compliance
- **ASTM D3985**: Standard Test Method for Oxygen Gas Transmission Rate Through Plastic Film.
- **ASTM F1249**: Standard Test Method for Water Vapor Transmission Rate Through Plastic Film.
- **FSSAI Packaging Regulations 2018**: Conformity for food contact materials and migration limits.
- **TRANSMAT Dataset**: literature-extracted permeability data (not independently validated; see report Phase 3 for unit issues).
