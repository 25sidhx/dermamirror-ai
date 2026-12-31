import { fetchRecommendations } from "../api.js";

const CATEGORIES = ["All", "Cleanser", "Treatment", "Serum", "Eye Care", "Moisturizer", "Sunscreen"];

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function safeUrl(value, allowDataImage = false) {
  const raw = String(value ?? "").trim();
  if (!raw) return "#";
  if (allowDataImage && /^data:image\/(?:png|jpeg|jpg|webp|svg\+xml);base64,/i.test(raw)) {
    return raw;
  }
  if (/^\/(?!\/)/.test(raw) || /^https?:\/\//i.test(raw)) {
    return raw;
  }
  return "#";
}

function bottleFallbackHtml(cat) {
  const label = escapeHtml(String(cat || "CARE").toUpperCase().slice(0, 8));
  return `<svg viewBox="0 0 80 80" width="64" height="64" fill="none" stroke="#8C7A6B" stroke-width="1.3">
    <rect x="26" y="24" width="28" height="44" rx="6" fill="#FAF7F2" stroke="#B7A896"/>
    <rect x="33" y="14" width="14" height="10" rx="2" fill="#E8DFD3" stroke="#B7A896"/>
    <line x1="31" y1="38" x2="49" y2="38" stroke="#D2C5B4"/>
    <text x="40" y="51" text-anchor="middle" font-size="6.5" fill="#6B5E53" stroke="none">${label}</text>
  </svg>`;
}

export function mount(container, appContext) {
  const state = appContext.getState();
  if (!state.analysisResult) {
    appContext.resetScan();
    return () => {};
  }

  const abortCtrl = new AbortController();
  const { signal } = abortCtrl;
  let currentData = state.analysisResult;
  let activeAmPm = "am";
  let activeCat = "All";

  container.innerHTML = `
    <section class="screen-view dm-page" aria-label="Skincare Recommendations">
      <div class="dm-page-head">
        <div>
          <span class="dm-label">Personal Skincare Editorial</span>
          <h1 class="serif dm-title">Your Curated Regimen</h1>
        </div>
        <div class="dm-head-actions">
          <button id="btnBackToResults" class="btn btn-ghost" type="button">← Back to Results</button>
          <button id="btnRecommendNewScan" class="btn btn-primary" type="button">Start New Scan</button>
        </div>
      </div>

      <div class="dm-guide-grid">
        <div class="dm-card dm-guide-card" style="background:var(--cream);">
          <span class="pill dm-pill-dark">Essential</span>
          <div>
            <strong class="serif dm-guide-title">Daily Foundation</strong>
            <p class="dm-guide-copy">Cleanser, Moisturizer, and Morning Sunscreen — protect your barrier first.</p>
          </div>
        </div>
        <div class="dm-card dm-guide-card">
          <span class="pill">Optional</span>
          <div>
            <strong class="serif dm-guide-title">Targeted Boosters</strong>
            <p class="dm-guide-copy">Treatments, Serums, and Eye Care — introduce one active at a time.</p>
          </div>
        </div>
      </div>

      <div id="dmRoutineCard" class="dm-card dm-routine-card-shell" style="margin-top:20px;">
        <div class="dm-night-stars" aria-hidden="true"></div>
        <div class="dm-row-between dm-routine-header">
          <div>
            <span class="dm-label" style="margin:0;">Personalized AM / PM Routine</span>
            <div class="dm-routine-sub">
              <span id="dmRoutineMood" class="serif">Morning Barrier &amp; UV Ritual</span>
              <span id="dmBundlePrice" class="mono dm-bundle-pill"></span>
            </div>
          </div>
          <div class="dm-seg-bar">
            <button class="dm-seg-btn active" type="button" data-ampm="am">☀ Morning (AM)</button>
            <button class="dm-seg-btn" type="button" data-ampm="pm">🌙 Evening (PM)</button>
          </div>
        </div>
        <div id="dmConflicts" class="dm-conflicts" hidden style="position:relative;z-index:1;"></div>
        <div id="dmRoutineGrid" class="dm-apothecary-shelf" style="position:relative;z-index:1;"></div>
      </div>

      <div class="dm-card" style="margin-top:20px;background:var(--bg);">
        <div class="dm-row-between" style="margin-bottom:14px;">
          <span class="dm-label" style="margin:0;">Curated Apothecary Shelf</span>
          <div class="dm-filter-bar">
            <select id="dmSkinType" class="dm-select" aria-label="Skin Type">
              <option value="all">Skin: Any</option>
              <option value="oily">Oily</option>
              <option value="dry">Dry</option>
              <option value="combination">Combination</option>
              <option value="sensitive">Sensitive</option>
              <option value="normal">Normal</option>
            </select>
            <select id="dmIngredient" class="dm-select" aria-label="Active Ingredient">
              <option value="all">All Actives</option>
              <option value="Niacinamide">Niacinamide</option>
              <option value="Salicylic">Salicylic Acid</option>
              <option value="Retinol">Retinol</option>
              <option value="Ascorbic">Vitamin C</option>
              <option value="Ceramides">Ceramides</option>
              <option value="Caffeine">Caffeine</option>
              <option value="Azelaic">Azelaic Acid</option>
              <option value="Glycolic">Glycolic Acid</option>
            </select>
            <select id="dmBudget" class="dm-select" aria-label="Budget Tier">
              <option value="all">All Budgets</option>
              <option value="budget">Budget (&lt; ₹800)</option>
              <option value="mid">Mid (₹800–₹1500)</option>
              <option value="premium">Luxury (₹1500+)</option>
            </select>
            <label class="dm-check">
              <input id="dmSafety" type="checkbox" /> Gentle Mode
            </label>
          </div>
        </div>

        <div id="dmCatBar" class="dm-cat-bar">
          ${CATEGORIES.map(
            (cat) =>
              `<button class="dm-seg-btn dm-cat-btn ${cat === activeCat ? "active" : ""}" type="button" data-cat="${cat}">${cat}</button>`
          ).join("")}
        </div>

        <div id="dmProdGrid" class="dm-prod-grid"></div>
      </div>
    </section>
  `;

  function renderBody() {
    const routineCardEl = container.querySelector("#dmRoutineCard");
    if (routineCardEl) {
      routineCardEl.classList.toggle("is-night", activeAmPm === "pm");
    }
    const moodEl = container.querySelector("#dmRoutineMood");
    if (moodEl) {
      moodEl.textContent =
        activeAmPm === "pm"
          ? "Evening Repair & Recovery Ritual"
          : "Morning Barrier & UV Ritual";
    }

    const conflictsEl = container.querySelector("#dmConflicts");
    const notes = currentData.conflict_notes || [];
    if (notes.length) {
      conflictsEl.hidden = false;
      conflictsEl.innerHTML = notes
        .map((n) => `<div class="pill warn" style="border-radius:12px;padding:10px 14px;">⚠ ${escapeHtml(n)}</div>`)
        .join("");
    } else {
      conflictsEl.hidden = true;
      conflictsEl.innerHTML = "";
    }

    const routineObj =
      activeAmPm === "pm"
        ? currentData.pm_routine || currentData.routine || {}
        : currentData.am_routine || currentData.routine || {};
    const entries = Object.entries(routineObj);
    const total = entries.reduce((sum, [, p]) => sum + Number(p?.price_inr || 0), 0);
    container.querySelector("#dmBundlePrice").textContent = entries.length ? `Core ₹${total}` : "";

    container.querySelector("#dmRoutineGrid").innerHTML = entries.length
      ? entries
          .map(([step, p], i) => {
            const fallback = bottleFallbackHtml(p.category || step);
            const imgUrl = p.image_url ? escapeHtml(safeUrl(p.image_url, true)) : "";
            const prodUrl = escapeHtml(safeUrl(p.product_url, false));
            const brand = escapeHtml(p.brand);
            const prodName = escapeHtml(p.product_name);
            const priceInr = escapeHtml(p.price_inr);
            const stepLabel = escapeHtml(step);
            const usageTip = escapeHtml(p.usage_tip || "");
            const qrUri = p.qr_data_uri ? escapeHtml(safeUrl(p.qr_data_uri, true)) : "";
            const photo = p.image_url
              ? `<img src="${imgUrl}" alt="${brand} ${prodName}" loading="lazy" onerror="this.style.display='none';this.nextElementSibling.style.display='grid';" /><div style="display:none;place-items:center;">${fallback}</div>`
              : fallback;
            const actives = (p.key_ingredients || []).slice(0, 2);
            return `
              <article class="dm-shelf-card dm-routine-step" style="animation-delay:${i * 70}ms;">
                <div class="dm-stack" style="gap:10px;">
                  <div class="dm-row-between" style="gap:6px;">
                    <span class="dm-step-lbl">0${i + 1} · ${stepLabel}</span>
                    <span class="pill ${p.is_essential ? "dm-pill-dark" : ""}" style="font-size:0.64rem;padding:2px 8px;">
                      ${p.is_essential ? "Essential" : "Optional"}
                    </span>
                  </div>
                  <div class="dm-shelf-photo">${photo}</div>
                  <div>
                    <div class="dm-step-lbl">${brand}</div>
                    <div class="dm-row-between" style="align-items:baseline;gap:8px;margin-top:2px;">
                      <h3 class="serif dm-shelf-name">${prodName}</h3>
                      <span class="mono dm-shelf-price">₹${priceInr}</span>
                    </div>
                  </div>
                  ${
                    actives.length
                      ? `<div class="dm-shelf-actives">
                          ${actives.map((ing) => `<span class="pill dm-active-pill">${escapeHtml(ing)}</span>`).join("")}
                        </div>`
                      : ""
                  }
                  <p class="dm-routine-tip">${usageTip}</p>
                </div>
                <div class="dm-shelf-foot">
                  <a class="dm-prod-link" href="${prodUrl}" target="_blank" rel="noopener">View →</a>
                  ${p.qr_data_uri ? `<img class="dm-qr-sm" src="${qrUri}" alt="QR Code for ${prodName}" />` : ""}
                </div>
              </article>
            `;
          })
          .join("")
      : `<div class="dm-muted-note">No routine steps match the current filters.</div>`;

    const recs = (currentData.recommendations || []).filter(
      (p) => activeCat === "All" || p.category === activeCat
    );
    container.querySelector("#dmProdGrid").innerHTML = recs.length
      ? recs
          .map((p) => {
            const fallback = bottleFallbackHtml(p.category);
            const imgUrl = p.image_url ? escapeHtml(safeUrl(p.image_url, true)) : "";
            const prodUrl = escapeHtml(safeUrl(p.product_url, false));
            const brand = escapeHtml(p.brand);
            const prodName = escapeHtml(p.product_name);
            const category = escapeHtml(p.category);
            const routineTime = escapeHtml(p.routine_time || "AM & PM");
            const priceInr = escapeHtml(p.price_inr);
            const usageTip = escapeHtml(p.usage_tip || "");
            const qrUri = p.qr_data_uri ? escapeHtml(safeUrl(p.qr_data_uri, true)) : "";
            const photo = p.image_url
              ? `<img src="${imgUrl}" alt="${brand} ${prodName}" loading="lazy" onerror="this.style.display='none';this.nextElementSibling.style.display='grid';" /><div style="display:none;place-items:center;">${fallback}</div>`
              : fallback;
            const benefits = Array.isArray(p.benefits) && p.benefits.length
              ? escapeHtml(p.benefits.join(" · "))
              : escapeHtml(p.why_recommended || "");
            return `
              <article class="dm-prod-card">
                <div class="dm-stack" style="gap:12px;">
                  <div class="dm-row-between" style="gap:6px;">
                    <span class="dm-step-lbl">${category}</span>
                    <div style="display:flex;gap:5px;">
                      <span class="pill ${p.is_essential ? "dm-pill-dark" : ""}">${p.is_essential ? "Essential" : "Optional"}</span>
                      <span class="pill">${routineTime}</span>
                    </div>
                  </div>
                  <div class="dm-prod-photo">${photo}</div>
                  <div>
                    <div class="dm-step-lbl">${brand}</div>
                    <div class="dm-row-between" style="align-items:baseline;gap:8px;margin-top:2px;">
                      <h3 class="serif dm-prod-name">${prodName}</h3>
                      <span class="mono" style="font-size:0.86rem;font-weight:600;flex-shrink:0;">₹${priceInr}</span>
                    </div>
                  </div>
                  <div style="display:flex;flex-wrap:wrap;gap:5px;">
                    ${(p.key_ingredients || [])
                      .map((ing) => `<span class="pill" style="background:var(--bg);">${escapeHtml(ing)}</span>`)
                      .join("")}
                  </div>
                  <div class="dm-prod-copy">
                    <div><strong>Benefits:</strong> ${benefits}</div>
                    <div><strong>How to use:</strong> ${usageTip}</div>
                  </div>
                </div>
                <div class="dm-prod-foot">
                  <a class="dm-prod-link" href="${prodUrl}" target="_blank" rel="noopener">View Product →</a>
                  ${p.qr_data_uri ? `<img class="dm-qr" src="${qrUri}" alt="QR Code for ${prodName}" />` : ""}
                </div>
              </article>
            `;
          })
          .join("")
      : `<div class="dm-muted-note">No products match the selected filters.</div>`;
  }

  // Restore saved preferences
  const prefs = state.preferences || {};
  container.querySelector("#dmSkinType").value = prefs.skin_type || "all";
  container.querySelector("#dmIngredient").value = prefs.ingredient || "all";
  container.querySelector("#dmBudget").value = prefs.budget_tier || "all";
  container.querySelector("#dmSafety").checked = prefs.safety_mode === "gentle_pregnancy_safe";

  container.querySelectorAll("[data-ampm]").forEach((btn) => {
    btn.addEventListener(
      "click",
      () => {
        container.querySelectorAll("[data-ampm]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        activeAmPm = btn.dataset.ampm;
        renderBody();
      },
      { signal }
    );
  });

  container.querySelectorAll("[data-cat]").forEach((btn) => {
    btn.addEventListener(
      "click",
      () => {
        container.querySelectorAll("[data-cat]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        activeCat = btn.dataset.cat;
        renderBody();
      },
      { signal }
    );
  });

  async function applyFilters() {
    const patch = {
      skin_type: container.querySelector("#dmSkinType").value,
      ingredient: container.querySelector("#dmIngredient").value,
      budget_tier: container.querySelector("#dmBudget").value,
      safety_mode: container.querySelector("#dmSafety").checked
        ? "gentle_pregnancy_safe"
        : "standard",
    };
    appContext.setPreferences(patch);
    try {
      const updated = await fetchRecommendations(
        {
          conditions: currentData.overall_conditions || [],
          ...patch,
        },
        signal
      );
      currentData = { ...currentData, ...updated };
      appContext.setAnalysisResult(currentData);
      renderBody();
    } catch (err) {
      if (!err?.isAborted) {
        container.querySelector("#dmProdGrid").innerHTML =
          `<div class="dm-muted-note">Could not refresh recommendations: ${escapeHtml(err.message)}</div>`;
      }
    }
  }

  for (const id of ["#dmSkinType", "#dmIngredient", "#dmBudget", "#dmSafety"]) {
    container.querySelector(id).addEventListener("change", applyFilters, { signal });
  }

  container.querySelector("#btnBackToResults").addEventListener(
    "click",
    () => appContext.navigate("results"),
    { signal }
  );
  container.querySelector("#btnRecommendNewScan").addEventListener(
    "click",
    () => appContext.resetScan(),
    { signal }
  );

  renderBody();

  return () => {
    abortCtrl.abort();
  };
}
