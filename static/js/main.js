/**
 * SafeStoreAI: Intelligent Food Packaging Decision Engine
 * Client-Side Realtime Interaction & Dynamic UI Controller
 * MoFPI Problem Statement ID: 26236
 */

document.addEventListener('DOMContentLoaded', () => {
    let commoditiesData = {};
    let modalQRCode = null;

    // Elements
    const commoditySelect = document.getElementById('commodity-select');
    const form = document.getElementById('recommendation-form');
    const btnExportSpec = document.getElementById('btn-export-spec');
    const topbarSpecBtn = document.getElementById('topbar-spec-btn');
    const sidebarSpecLink = document.getElementById('sidebar-spec-link');
    const topbarCurrentView = document.getElementById('topbar-current-view');

    // Advanced Parameters Toggle
    const btnToggleAdvanced = document.getElementById('btn-toggle-advanced');
    const advancedPanel = document.getElementById('advanced-panel');
    const advancedChevron = document.getElementById('advanced-chevron');

    // QR Modal Elements
    const qrModal = document.getElementById('qr-modal');
    const modalCloseBtn = document.getElementById('modal-close-btn');
    const btnOpenQr = document.getElementById('btn-open-qr');
    const sidebarQrTrigger = document.getElementById('sidebar-qr-trigger');
    const btnModalPrint = document.getElementById('btn-modal-print');

    // Mobile Sidebar
    const sidebarToggle = document.getElementById('sidebar-toggle');
    const appSidebar = document.getElementById('app-sidebar');

    // --------------------------------------------------------------------------
    // 1. TAB SYSTEM INITIALIZATION & SWITCHING
    // --------------------------------------------------------------------------
    const tabTitles = {
        'recommendation': 'Packaging Recommendation Engine',
        'materials': 'Packaging Materials & Laminates Database',
        'analysis': 'Barrier Kinetics, MAP Engine & Scoring Analysis',
        'sources': 'Datasets, Standards & Scientific Audit Trail',
        'settings': 'System Information & Solution Architecture'
    };

    function switchTab(tabId) {
        if (!tabId) tabId = 'recommendation';
        
        // Remove active class from all tabs & content
        document.querySelectorAll('.tab-pill').forEach(el => el.classList.remove('active'));
        document.querySelectorAll('.nav-item').forEach(el => el.classList.remove('active'));
        document.querySelectorAll('.tab-content').forEach(el => el.classList.remove('active'));

        // Activate matching tab pill
        const matchingPill = document.querySelector(`.tab-pill[data-tab-target="${tabId}"]`);
        if (matchingPill) matchingPill.classList.add('active');

        // Activate matching sidebar item
        const matchingNav = document.querySelector(`.nav-item[data-tab="${tabId}"]`);
        if (matchingNav) matchingNav.classList.add('active');

        // Activate matching pane
        const targetPane = document.getElementById(`tab-pane-${tabId}`);
        if (targetPane) {
            targetPane.classList.add('active');
        }

        // Update Topbar View Subtitle
        if (topbarCurrentView && tabTitles[tabId]) {
            topbarCurrentView.textContent = tabTitles[tabId];
        }

        // Close mobile sidebar if open
        if (appSidebar && appSidebar.classList.contains('open')) {
            appSidebar.classList.remove('open');
        }
    }

    // Top tab pill click handler
    document.querySelectorAll('.tab-pill').forEach(button => {
        button.addEventListener('click', () => {
            const target = button.getAttribute('data-tab-target');
            window.location.hash = target;
            switchTab(target);
        });
    });

    // Sidebar navigation click handler
    document.querySelectorAll('.sidebar-nav .nav-item').forEach(link => {
        link.addEventListener('click', (e) => {
            const tabTarget = link.getAttribute('data-tab');
            if (tabTarget) {
                e.preventDefault();
                window.location.hash = tabTarget;
                switchTab(tabTarget);
            }
        });
    });

    // Link triggers with data-tab-target inside content
    document.querySelectorAll('[data-tab-target]').forEach(trigger => {
        if (!trigger.classList.contains('tab-pill')) {
            trigger.addEventListener('click', () => {
                const target = trigger.getAttribute('data-tab-target');
                window.location.hash = target;
                switchTab(target);
            });
        }
    });

    // Handle hash on initial page load
    const initialHash = window.location.hash.replace('#', '');
    if (initialHash && document.getElementById(`tab-pane-${initialHash}`)) {
        switchTab(initialHash);
    } else {
        switchTab('recommendation');
    }

    // Listen for hashchange events
    window.addEventListener('hashchange', () => {
        const hash = window.location.hash.replace('#', '');
        if (hash) switchTab(hash);
    });

    // --------------------------------------------------------------------------
    // 2. ADVANCED PARAMETERS COLLAPSIBLE ACCORDION
    // --------------------------------------------------------------------------
    if (btnToggleAdvanced && advancedPanel) {
        btnToggleAdvanced.addEventListener('click', () => {
            const isHidden = advancedPanel.style.display === 'none';
            if (isHidden) {
                advancedPanel.style.display = 'block';
                btnToggleAdvanced.setAttribute('aria-expanded', 'true');
                if (advancedChevron) advancedChevron.classList.add('rotate');
            } else {
                advancedPanel.style.display = 'none';
                btnToggleAdvanced.setAttribute('aria-expanded', 'false');
                if (advancedChevron) advancedChevron.classList.remove('rotate');
            }
        });
    }

    // --------------------------------------------------------------------------
    // 3. COMMODITY DATABASE & AUTO-FILL
    // --------------------------------------------------------------------------
    fetch('/api/commodities')
        .then(res => res.json())
        .then(data => {
            if (data.status === 'success') {
                commoditiesData = data.commodities;
            }
        })
        .catch(err => console.error("Error loading commodities:", err));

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

                // Auto submit to run recommendation engine in realtime
                form.dispatchEvent(new Event('submit'));
            } else if (selected === 'Custom Commodity') {
                document.getElementById('category-input').value = 'Custom Food Commodity';
            }
        });
    }

    // --------------------------------------------------------------------------
    // 4. REALTIME RECOMMENDATION SUBMISSION & DASHBOARD UPDATE
    // --------------------------------------------------------------------------
    if (form) {
        form.addEventListener('submit', (e) => {
            e.preventDefault();
            const submitBtn = document.getElementById('btn-submit');
            const originalBtnHtml = submitBtn.innerHTML;
            
            submitBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Analyzing Barrier Kinetics...';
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

    function updateDashboard(data) {
        const commName = data.commodity;
        const p = data.input_parameters;
        const prim = data.primary_recommendation;
        const eco = data.eco_recommendation;
        const econ = data.economical_recommendation;
        const reqs = data.barrier_requirements;
        const map = data.map_specifications;

        // 1. Update Spec Sheet Links (Topbar, Sidebar, Recommendation Card)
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
        }).toString();

        const specUrl = `/spec-sheet?${query}`;
        if (btnExportSpec) btnExportSpec.href = specUrl;
        if (topbarSpecBtn) topbarSpecBtn.href = specUrl;
        if (sidebarSpecLink) sidebarSpecLink.href = specUrl;

        // 2. Update Primary Recommendation Card
        document.getElementById('prim-name').textContent = prim.material.name;
        document.getElementById('prim-structure').textContent = prim.material.structure;
        document.getElementById('prim-score').textContent = prim.total_score;
        document.getElementById('prim-shelf-life').textContent = prim.predicted_shelf_life_days;
        document.getElementById('prim-otr').textContent = prim.material.typical_otr;
        document.getElementById('prim-wvtr').textContent = prim.material.typical_wvtr;
        document.getElementById('prim-thickness').textContent = prim.material.thickness_um;
        document.getElementById('prim-recycling').textContent = prim.material.recyclability_grade;
        
        const sealClean = prim.material.sealability.split('(')[0].trim();
        document.getElementById('feat-seal-title').textContent = sealClean || 'Good Seal';

        if (reqs.is_fresh_produce) {
            document.getElementById('feat-barrier-title').textContent = "Breathable EMAP";
            document.getElementById('feat-barrier-desc').textContent = "Controlled O₂/CO₂ Permeation";
        } else {
            document.getElementById('feat-barrier-title').textContent = "High Barrier";
            document.getElementById('feat-barrier-desc').textContent = "O₂ & Moisture Protected";
        }

        // 3. Dynamic "Why this recommendation?" Generator
        const whyList = document.getElementById('why-rec-list');
        if (whyList) {
            let reasons = [];
            if (reqs.is_fresh_produce) {
                reasons.push("Controlled oxygen breathability prevents anaerobic fermentation and ethanol off-flavor.");
                reasons.push(`Regulates internal atmosphere for high respiration produce (${p.respiration_rate_mg_co2_kg_h} mg CO₂/kg·h).`);
                reasons.push(`Extends freshness window up to ${prim.predicted_shelf_life_days} days under chilled storage (${p.storage_temp_C}°C).`);
            } else {
                if (parseFloat(p.fat_pct) > 15.0) {
                    reasons.push("Ultra-low OTR barrier blocks atmospheric oxygen to prevent lipid rancidity and off-odors.");
                } else {
                    reasons.push("Optimum gas transmission barrier protects volatile aromatic compounds and flavor.");
                }

                if (parseFloat(p.moisture_pct) < 6.0) {
                    reasons.push("Strict moisture vapor barrier (WVTR) prevents moisture absorption and maintains crisp texture.");
                } else {
                    reasons.push("Balanced moisture barrier prevents product desiccation and weight loss.");
                }

                reasons.push(`Maintains commercial quality for ${prim.predicted_shelf_life_days}+ days at ${p.storage_temp_C}°C / ${p.rh_pct}% RH.`);
            }

            whyList.innerHTML = reasons.map(r => `
                <li><i class="fa-solid fa-check text-emerald"></i> <span>${r}</span></li>
            `).join('');
        }

        // 4. Update Eco-Friendly Card
        document.getElementById('eco-name').textContent = eco.material.name;
        document.getElementById('eco-structure').textContent = eco.material.structure;
        document.getElementById('eco-score').textContent = eco.total_score;
        document.getElementById('eco-shelf-life').textContent = `${eco.predicted_shelf_life_days}d`;
        document.getElementById('eco-carbon').textContent = `${eco.material.carbon_footprint_kg_co2_per_kg} kg CO₂`;
        document.getElementById('eco-recycling').textContent = eco.material.recyclability_grade.split('(')[0];

        // 5. Update Economical Card
        document.getElementById('econ-name').textContent = econ.material.name;
        document.getElementById('econ-structure').textContent = econ.material.structure;
        document.getElementById('econ-score').textContent = econ.total_score;
        document.getElementById('econ-shelf-life').textContent = `${econ.predicted_shelf_life_days}d`;
        document.getElementById('econ-cost').textContent = econ.material.cost_tier;
        document.getElementById('econ-puncture').textContent = econ.material.puncture_resistance.split('(')[0];

        // 6. Update Barrier Analysis Pane
        document.getElementById('analysis-film-type').textContent = reqs.is_fresh_produce ? "Breathable (EMAP)" : "High Barrier";
        document.getElementById('analysis-max-otr').textContent = reqs.max_allowable_otr;
        document.getElementById('analysis-mat-otr').textContent = prim.material.typical_otr;
        document.getElementById('analysis-max-wvtr').textContent = reqs.max_allowable_wvtr;
        document.getElementById('analysis-mat-wvtr').textContent = prim.material.typical_wvtr;

        // 7. Update MAP Pane
        const mapPill = document.getElementById('map-status-pill');
        if (map.is_applicable) {
            mapPill.className = 'badge-pill active';
            mapPill.textContent = 'MAP Recommended';
        } else {
            mapPill.className = 'badge-pill inactive';
            mapPill.textContent = 'Standard Atmospheric Pack';
        }
        document.getElementById('map-o2').textContent = `${map.o2_pct}%`;
        document.getElementById('map-co2').textContent = `${map.co2_pct}%`;
        document.getElementById('map-n2').textContent = `${map.n2_pct}%`;
        document.getElementById('bar-o2').style.width = `${map.o2_pct}%`;
        document.getElementById('bar-co2').style.width = `${map.co2_pct}%`;
        document.getElementById('bar-n2').style.width = `${map.n2_pct}%`;
        document.getElementById('map-mech').textContent = map.mechanism;
        document.getElementById('map-headspace').textContent = map.headspace_ratio;
        document.getElementById('map-spec-note').innerHTML = `<i class="fa-solid fa-circle-info text-emerald"></i> ${map.special_requirement}`;

        // 8. Update Multi-Criteria Scoring Breakdown
        document.getElementById('analysis-total-score').textContent = prim.total_score;
        document.getElementById('score-barrier-val').innerHTML = `${prim.barrier_score} <small>/ 45</small>`;
        document.getElementById('score-mech-val').innerHTML = `${prim.mechanical_score} <small>/ 20</small>`;
        document.getElementById('score-seal-val').innerHTML = `${prim.seal_score} <small>/ 15</small>`;
        document.getElementById('score-eco-val').innerHTML = `${prim.sustainability_score} <small>/ 20</small>`;

        // 9. Update Ranked Candidates Table
        const tbody = document.getElementById('ranked-tbody');
        if (tbody && data.all_ranked_solutions) {
            tbody.innerHTML = '';
            data.all_ranked_solutions.forEach((item, index) => {
                const tr = document.createElement('tr');
                tr.innerHTML = `
                    <td>
                        <div class="table-mat-name">
                            <span class="rank-num">#${index + 1}</span>
                            <div>
                                <strong>${item.material.name}</strong>
                                <div class="text-muted small-text">${item.material.type}</div>
                            </div>
                        </div>
                    </td>
                    <td class="font-mono">${item.material.thickness_um} µm</td>
                    <td class="font-mono">${item.material.typical_otr}</td>
                    <td class="font-mono">${item.material.typical_wvtr}</td>
                    <td><span class="badge-recycling">${item.material.recyclability_grade}</span></td>
                    <td class="font-mono font-bold text-emerald">${item.predicted_shelf_life_days} days</td>
                    <td>
                        <div class="table-score-pill">
                            <span class="score-val">${item.total_score}</span>
                        </div>
                    </td>
                `;
                tbody.appendChild(tr);
            });
        }

        // 10. Update QR Modal Data
        document.getElementById('modal-qr-commodity').textContent = commName;
        const batchCode = `MOFPI-FP-${Date.now().toString().slice(-6)}`;
        document.getElementById('modal-qr-code').textContent = batchCode;
    }

    // --------------------------------------------------------------------------
    // 5. MATERIALS CATALOG FILTERING & SEARCH
    // --------------------------------------------------------------------------
    const searchInput = document.getElementById('materials-search-input');
    const filterChips = document.querySelectorAll('.filter-chip');
    const matCards = document.querySelectorAll('.mat-item-card');

    function filterMaterials() {
        const query = (searchInput ? searchInput.value.toLowerCase().trim() : '');
        const activeChip = document.querySelector('.filter-chip.active');
        const selectedCategory = activeChip ? activeChip.getAttribute('data-category') : 'all';

        matCards.forEach(card => {
            const cardCategory = card.getAttribute('data-mat-category') || '';
            const cardName = card.getAttribute('data-mat-name') || '';
            const textContent = card.innerText.toLowerCase();

            const matchesCategory = (selectedCategory === 'all' || cardCategory === selectedCategory || cardCategory.includes(selectedCategory));
            const matchesQuery = !query || cardName.includes(query) || textContent.includes(query);

            if (matchesCategory && matchesQuery) {
                card.style.display = 'flex';
            } else {
                card.style.display = 'none';
            }
        });
    }

    if (searchInput) {
        searchInput.addEventListener('input', filterMaterials);
    }

    filterChips.forEach(chip => {
        chip.addEventListener('click', () => {
            filterChips.forEach(c => c.classList.remove('active'));
            chip.classList.add('active');
            filterMaterials();
        });
    });

    // --------------------------------------------------------------------------
    // 6. QR CODE MODAL & PRINTING
    // --------------------------------------------------------------------------
    function renderQRCode() {
        const qrBox = document.getElementById('modal-qrcode-box');
        if (!qrBox) return;
        qrBox.innerHTML = '';

        const commodity = document.getElementById('modal-qr-commodity').textContent || "Potato Chips (Fried Crisps)";
        const batchCode = document.getElementById('modal-qr-code').textContent || "BATCH-MOFPI-2026-OK";
        const qrUrl = `https://mofpi.gov.in/verify/${encodeURIComponent(batchCode)}?commodity=${encodeURIComponent(commodity)}`;

        try {
            modalQRCode = new QRCode(qrBox, {
                text: qrUrl,
                width: 110,
                height: 110,
                colorDark: "#065f46",
                colorLight: "#ffffff",
                correctLevel: QRCode.CorrectLevel.M
            });
        } catch (e) {
            console.warn("QR code renderer initialized:", e);
        }
    }

    function openModal() {
        if (qrModal) {
            qrModal.classList.add('open');
            renderQRCode();
        }
    }

    function closeModal() {
        if (qrModal) {
            qrModal.classList.remove('open');
        }
    }

    if (btnOpenQr) btnOpenQr.addEventListener('click', openModal);
    if (sidebarQrTrigger) sidebarQrTrigger.addEventListener('click', openModal);
    if (modalCloseBtn) modalCloseBtn.addEventListener('click', closeModal);

    if (qrModal) {
        qrModal.addEventListener('click', (e) => {
            if (e.target === qrModal) closeModal();
        });
    }

    if (btnModalPrint) {
        btnModalPrint.addEventListener('click', () => {
            window.print();
        });
    }

    // --------------------------------------------------------------------------
    // 7. MOBILE SIDEBAR TOGGLE
    // --------------------------------------------------------------------------
    if (sidebarToggle && appSidebar) {
        sidebarToggle.addEventListener('click', () => {
            appSidebar.classList.toggle('open');
        });
    }
});
