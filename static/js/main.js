/**
 * SmartPack-AI: Client-Side Interactive Engine
 * Connects UI with Flask recommendation API and dynamic QR generator
 */

document.addEventListener('DOMContentLoaded', () => {
    let commoditiesData = {};
    let currentQRCode = null;

    // Fetch commodities metadata
    fetch('/api/commodities')
        .then(res => res.json())
        .then(data => {
            if (data.status === 'success') {
                commoditiesData = data.commodities;
            }
        })
        .catch(err => console.error("Error loading commodities:", err));

    const commoditySelect = document.getElementById('commodity-select');
    const form = document.getElementById('recommendation-form');
    const btnExportSpec = document.getElementById('btn-export-spec');

    // Initialize initial QR code
    initQRCode("Potato Chips (Fried Crisps)", "12.0", "0.8");

    // Handle commodity dropdown change -> autofill fields
    if (commoditySelect) {
        commoditySelect.addEventListener('change', (e) => {
            const selected = e.target.value;
            if (selected && commoditiesData[selected]) {
                const item = commoditiesData[selected];
                document.getElementById('category-input').value = item.category || '';
                document.getElementById('moisture-input').value = item.moisture_pct ?? 10;
                document.getElementById('fat-input').value = item.fat_pct ?? 0;
                document.getElementById('ph-input').value = item.ph ?? 6.0;
                document.getElementById('respiration-class').value = item.respiration_class || 'None';
                document.getElementById('respiration-rate').value = item.respiration_rate_mg_co2_kg_h ?? 0;
                document.getElementById('storage-type').value = item.storage_type || 'ambient';
                document.getElementById('temp-input').value = item.storage_temp_C ?? 25;
                document.getElementById('rh-input').value = item.rh_pct ?? 60;
                document.getElementById('shelf-life-input').value = item.target_shelf_life_days ?? 30;

                // Auto submit to refresh dashboard
                form.dispatchEvent(new Event('submit'));
            } else if (selected === 'Custom Commodity') {
                document.getElementById('category-input').value = 'Custom Food Commodity';
            }
        });
    }

    // Handle AJAX form submission
    if (form) {
        form.addEventListener('submit', (e) => {
            e.preventDefault();
            const submitBtn = document.getElementById('btn-submit');
            const originalBtnHtml = submitBtn.innerHTML;
            submitBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Analyzing Barrier Physics...';
            submitBtn.disabled = true;

            const formData = new FormData(form);
            const payload = Object.fromEntries(formData.entries());

            fetch('/api/recommend', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            })
            .then(res => res.json())
            .then(response => {
                submitBtn.innerHTML = originalBtnHtml;
                submitBtn.disabled = false;

                if (response.status === 'success') {
                    updateDashboard(response.data);
                } else {
                    alert('Recommendation error: ' + response.message);
                }
            })
            .catch(err => {
                submitBtn.innerHTML = originalBtnHtml;
                submitBtn.disabled = false;
                console.error("API error:", err);
            });
        });
    }

    // Handle print button
    const printActionBtn = document.getElementById('btn-print-action');
    if (printActionBtn) {
        printActionBtn.addEventListener('click', () => {
            window.print();
        });
    }

    function updateDashboard(data) {
        const commName = data.commodity;
        document.getElementById('results-for-label').innerHTML = `Displaying recommendations for: <strong>${commName}</strong>`;

        // Update Spec Sheet Export Button Link
        if (btnExportSpec) {
            const p = data.input_parameters;
            const query = new URLSearchParams({
                commodity: commName,
                moisture: p.moisture_pct,
                fat: p.fat_pct,
                ph: p.ph,
                storage_type: p.storage_type,
                temp: p.storage_temp_C,
                rh: p.rh_pct,
                shelf_life: p.desired_shelf_life_days,
                transport: p.transport_condition,
            });
            btnExportSpec.href = `/spec-sheet?${query.toString()}`;
        }

        // Update KPIs
        const reqs = data.barrier_requirements;
        document.getElementById('kpi-otr').textContent = reqs.max_allowable_otr;
        document.getElementById('kpi-wvtr').textContent = reqs.max_allowable_wvtr;
        document.getElementById('kpi-shelf-life').textContent = data.primary_recommendation.predicted_shelf_life_days;
        document.getElementById('kpi-film-type').textContent = reqs.is_fresh_produce ? "Breathable (EMAP)" : "High Barrier";

        // Update Primary Card
        const prim = data.primary_recommendation;
        document.getElementById('prim-name').textContent = prim.material.name;
        document.getElementById('prim-score').textContent = prim.total_score;
        document.getElementById('prim-structure').querySelector('span').textContent = prim.material.structure;
        document.getElementById('prim-thickness').textContent = `${prim.material.thickness_um} µm`;
        document.getElementById('prim-otr').textContent = `${prim.material.typical_otr} cm³/m²·d`;
        document.getElementById('prim-wvtr').textContent = `${prim.material.typical_wvtr} g/m²·d`;
        document.getElementById('prim-puncture').textContent = prim.material.puncture_resistance;
        document.getElementById('prim-seal').textContent = prim.material.sealability;
        document.getElementById('prim-recycling').textContent = prim.material.recyclability_grade;

        // Update Eco Card
        const eco = data.eco_recommendation;
        document.getElementById('eco-name').textContent = eco.material.name;
        document.getElementById('eco-score').textContent = eco.total_score;
        document.getElementById('eco-structure').querySelector('span').textContent = eco.material.structure;
        document.getElementById('eco-thickness').textContent = `${eco.material.thickness_um} µm`;
        document.getElementById('eco-carbon').textContent = `${eco.material.carbon_footprint_kg_co2_per_kg} kg CO₂/kg`;
        document.getElementById('eco-shelf-life').textContent = `${eco.predicted_shelf_life_days} Days`;
        document.getElementById('eco-cost').textContent = eco.material.cost_tier;
        document.getElementById('eco-tag').textContent = eco.material.sustainability_tag;
        document.getElementById('eco-recycling').textContent = eco.material.recyclability_grade;

        // Update Econ Card
        const econ = data.economical_recommendation;
        document.getElementById('econ-name').textContent = econ.material.name;
        document.getElementById('econ-score').textContent = econ.total_score;
        document.getElementById('econ-structure').querySelector('span').textContent = econ.material.structure;
        document.getElementById('econ-thickness').textContent = `${econ.material.thickness_um} µm`;
        document.getElementById('econ-cost').textContent = econ.material.cost_tier;
        document.getElementById('econ-shelf-life').textContent = `${econ.predicted_shelf_life_days} Days`;
        document.getElementById('econ-puncture').textContent = econ.material.puncture_resistance;
        document.getElementById('econ-recycling').textContent = econ.material.recyclability_grade;

        // Update MAP Panel
        const map = data.map_specifications;
        const mapPill = document.getElementById('map-status-pill');
        if (map.is_applicable) {
            mapPill.className = 'badge-pill active';
            mapPill.textContent = 'MAP Recommended';
        } else {
            mapPill.className = 'badge-pill inactive';
            mapPill.textContent = 'Standard Pack';
        }
        document.getElementById('map-o2').textContent = `${map.o2_pct}%`;
        document.getElementById('map-co2').textContent = `${map.co2_pct}%`;
        document.getElementById('map-n2').textContent = `${map.n2_pct}%`;
        document.getElementById('bar-o2').style.width = `${map.o2_pct}%`;
        document.getElementById('bar-co2').style.width = `${map.co2_pct}%`;
        document.getElementById('bar-n2').style.width = `${map.n2_pct}%`;
        document.getElementById('map-mech').textContent = map.mechanism;
        document.getElementById('map-headspace').textContent = map.headspace_ratio;
        document.getElementById('map-spec-note').textContent = map.special_requirement;

        // Update QR Section
        document.getElementById('qr-commodity-title').textContent = commName;
        const batchCode = `MOFPI-FP-${Date.now().toString().slice(-6)}`;
        document.getElementById('qr-spec-code').textContent = batchCode;
        initQRCode(commName, prim.material.typical_otr, prim.material.typical_wvtr);

        // Update Ranked Candidates Table
        const tbody = document.getElementById('ranked-tbody');
        tbody.innerHTML = '';
        data.all_ranked_solutions.forEach(item => {
            const tr = document.createElement('tr');
            tr.innerHTML = `
                <td>
                    <strong>${item.material.name}</strong>
                    <div class="text-muted small-text">${item.material.type}</div>
                </td>
                <td>${item.material.thickness_um} µm</td>
                <td>${item.material.typical_otr}</td>
                <td>${item.material.typical_wvtr}</td>
                <td><span class="badge-recycling">${item.material.recyclability_grade}</span></td>
                <td><span class="score-badge">${item.total_score}</span></td>
            `;
            tbody.appendChild(tr);
        });
    }

    function initQRCode(commodity, otr, wvtr) {
        const qrContainer = document.getElementById("qrcode-box");
        if (!qrContainer) return;
        qrContainer.innerHTML = '';
        const qrContent = `https://mofpi.gov.in/verify?comm=${encodeURIComponent(commodity)}&otr=${otr}&wvtr=${wvtr}&std=ASTM-F1249`;
        try {
            currentQRCode = new QRCode(qrContainer, {
                text: qrContent,
                width: 90,
                height: 90,
                colorDark : "#0a4d2e",
                colorLight : "#ffffff",
                correctLevel : QRCode.CorrectLevel.M
            });
        } catch (e) {
            console.warn("QRCode lib loading:", e);
        }
    }
});
