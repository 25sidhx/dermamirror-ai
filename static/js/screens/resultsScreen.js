function buildPlainEnglishSummary(conditions, scores, rawMetrics) {
  const map = {};
  for (const c of conditions) {
    map[String(c.condition || "").toUpperCase()] = Number(c.confidence || 0);
  }

  const healthyScore = map["HEALTHY SKIN"] || 0;
  const concerns = [];
  const positives = [];
  const focusActions = [];

  if ((map["HORMONAL ACNE"] || 0) >= 0.35) {
    concerns.push("active acne/breakout signals");
    focusActions.push("salicylic acid or gentle BHA clearing");
  } else if ((map["HORMONAL ACNE"] || 0) > 0 && (map["HORMONAL ACNE"] || 0) < 0.2) {
    positives.push("low acne activity");
  }

  if ((map["FACE REDNESS"] || 0) >= 0.35 || (scores.redness || 0) >= 0.38) {
    concerns.push("visible redness or mild sensitivity");
    focusActions.push("soothing barrier actives like niacinamide or azelaic acid");
  } else if ((scores.redness || 0) < 0.2) {
    positives.push("calm, low-redness tone");
  }

  if ((map["OILY SKIN"] || 0) >= 0.4 || (scores.oiliness || 0) >= 0.45) {
    concerns.push("excess oil / T-zone shine");
    focusActions.push("lightweight oil-free hydration");
  }

  if ((map["DRY SKIN"] || 0) >= 0.45) {
    concerns.push("signs of dryness or moisture loss");
    focusActions.push("ceramide-rich barrier moisturizing");
  }

  if ((scores.dark_circles || 0) >= 0.25) {
    concerns.push("under-eye shadowing");
    focusActions.push("caffeine/peptide eye care & sleep support");
  }

  if ((scores.wrinkles_texture || 0) >= 0.42) {
    concerns.push("fine texture lines on forehead or eye zones");
    focusActions.push("gentle resurfacing and daily sunscreen");
  }

  if ((scores.pigmentation || 0) >= 0.38) {
    concerns.push("uneven pigmentation patches");
    focusActions.push("brightening antioxidants + strict AM SPF");
  }

  let headline = "";
  let detail = "";
  if (!concerns.length || (healthyScore >= 0.75 && concerns.length <= 1)) {
    headline = concerns.length
      ? `Mostly balanced skin with mild ${concerns[0]}.`
      : "Your skin looks balanced and healthy right now.";
    detail = positives.length
      ? `Good signs: ${positives.join(", ")}. Keep your routine simple with a gentle cleanser, moisturizer, and daily sunscreen${focusActions.length ? `, plus ${focusActions[0]}.` : "."}`
      : `Maintain your barrier with daily cleansing, light hydration, and SPF${focusActions.length ? `, plus ${focusActions[0]}.` : "."}`;
  } else {
    const listed =
      concerns.length === 1
        ? concerns[0]
        : `${concerns.slice(0, -1).join(", ")} and ${concerns[concerns.length - 1]}`;
    headline = `Your skin currently shows ${listed}.`;
    const posNote = positives.length ? ` On the positive side: ${positives.join(", ")}.` : "";
    const actNote = focusActions.length
      ? ` Best next focus: ${focusActions.slice(0, 2).join(" and ")}.`
      : "";
    detail = `${posNote}${actNote}`.trim();
  }

  const toneNote =
    rawMetrics?.phototype && rawMetrics?.ita_deg !== undefined
      ? `Estimated phototype: ${rawMetrics.phototype} (ITA ${rawMetrics.ita_deg}°).`
      : "";

  return { headline, detail, toneNote };
}

export function mount(container, appContext) {
  const { analysisResult } = appContext.getState();
  if (!analysisResult) {
    appContext.resetScan();
    return () => {};
  }

  const abortCtrl = new AbortController();
  const { signal } = abortCtrl;

  const conditions = Array.isArray(analysisResult.overall_conditions)
    ? analysisResult.overall_conditions
    : [];
  const fp = analysisResult.face_profile || {};
  const scores = analysisResult.cv_biomarkers?.scores || {};
  const rawMetrics = analysisResult.cv_biomarkers?.raw_metrics || {};
  const regs = fp.region_measurements || {};
  const maps = analysisResult.visual_maps || {};
  const metrics = analysisResult.metrics || {};

  const symScore =
    fp.symmetry?.overall_symmetry ?? fp.symmetry?.geometric_symmetry ?? 0;
  const symPct = Math.round(Number(symScore) * 100);
  const top2 = conditions.filter((c) => c.condition !== "HEALTHY SKIN").slice(0, 2);
  const titleList = top2.length ? top2 : conditions.slice(0, 2);
  const titleText = titleList.length
    ? titleList
        .map((c) =>
          String(c.condition || "")
            .toLowerCase()
            .replace(/\b\w/g, (ch) => ch.toUpperCase())
        )
        .join(" & ")
    : "Skin Assessment";

  const summary = buildPlainEnglishSummary(conditions, scores, rawMetrics);

  const bioLabels = {
    redness: "Redness (CIE a*)",
    oiliness: "Oiliness (Shine)",
    dark_circles: "Under-Eye Contrast",
    wrinkles_texture: "Texture & Lines",
    pigmentation: "Pigmentation Variance",
  };

  container.innerHTML = `
    <section class="screen-view dm-page" aria-label="Skin Analysis Results">
      <div class="dm-page-head">
        <div>
          <span class="dm-label">Facial Analysis Report</span>
          <h1 class="serif dm-title">${titleText}</h1>
          <p class="dm-report-lead">${summary.headline}</p>
        </div>
        <div class="dm-head-actions">
          <button id="btnResultsNewScan" class="btn btn-ghost" type="button">Start New Scan</button>
          <button id="btnViewRecommendations" class="btn btn-primary" type="button">
            View Skincare Recommendations →
          </button>
        </div>
      </div>

      <div class="dm-results-grid">
        <div class="dm-card dm-stack">
          <div class="dm-row-between">
            <span class="dm-label" style="margin:0;">Facial Analysis Visualization</span>
            <span class="pill ok mono">${symPct}% Symmetry</span>
          </div>

          ${
            maps.zone_map
              ? `
            <div class="dm-ba-box">
              <img id="baBeforeImg" src="${maps.original || maps.zone_map}" alt="Original Face" />
              <img id="visMapImg" class="dm-ba-after" src="${maps.zone_map}" alt="Skin Overlay" />
              <div class="dm-ba-divider" id="baDivider"></div>
              <div class="dm-ba-handle" id="baHandle">⇄</div>
              <span class="dm-ba-lbl" style="left:10px;">RAW</span>
              <span class="dm-ba-lbl" style="right:10px;" id="baAfterLbl">ZONES</span>
              <input id="baSlider" class="dm-ba-range" type="range" min="0" max="100" value="50" aria-label="Before and after comparison slider" />
            </div>
            <div class="dm-seg-bar">
              <button class="dm-seg-btn active" type="button" data-vismap="zone_map">Zones</button>
              <button class="dm-seg-btn" type="button" data-vismap="redness_map">Redness</button>
              <button class="dm-seg-btn" type="button" data-vismap="oiliness_map">Oiliness</button>
              ${maps.skin_mask_map ? `<button class="dm-seg-btn" type="button" data-vismap="skin_mask_map">Skin Mask</button>` : ""}
            </div>
          `
              : `<div class="dm-muted-note">No visual map available for this capture.</div>`
          }

          ${summary.toneNote ? `<div class="dm-muted-note mono" style="padding:0;font-size:0.76rem;">${summary.toneNote}</div>` : ""}
        </div>

        <div class="dm-stack">
          <div class="dm-card">
            <div class="dm-row-between" style="margin-bottom:10px;">
              <span class="dm-label" style="margin:0;">Detected Skin Conditions</span>
              ${
                metrics.model_mode === "multilabel_calibrated"
                  ? `<span class="pill ok" style="font-size:0.66rem;">Calibrated Multi-Label</span>`
                  : ""
              }
            </div>

            <div class="dm-skin-summary">
              <span class="dm-skin-summary-eyebrow">What's going on right now</span>
              <p class="dm-skin-summary-headline serif">${summary.headline}</p>
              ${summary.detail ? `<p class="dm-skin-summary-detail">${summary.detail}</p>` : ""}
            </div>

            ${conditions
              .slice(0, 5)
              .map((c) => {
                const pct = Math.round(Number(c.confidence || 0) * 100);
                const isHealthy = String(c.condition || "").toUpperCase() === "HEALTHY SKIN";
                const cls = isHealthy
                  ? "ok"
                  : c.severity === "High"
                  ? "bad"
                  : c.severity === "Moderate"
                  ? "warn"
                  : "ok";
                const badgeText = isHealthy ? `${pct}% · Clear` : `${pct}% · ${c.severity}`;
                return `
                  <div class="dm-bar-row">
                    <span class="dm-bar-name">${c.condition}</span>
                    <div class="dm-bar-bg"><div class="dm-bar-fill ${isHealthy ? "is-healthy" : ""}" style="width:${pct}%"></div></div>
                    <span class="pill ${cls}" style="justify-content:center;">${badgeText}</span>
                  </div>
                `;
              })
              .join("")}
          </div>

          <div class="dm-card">
            <span class="dm-label">Optical Biomarkers</span>
            ${Object.entries(scores)
              .map(([k, v]) => {
                const pct = Math.round(Number(v || 0) * 100);
                return `
                  <div class="dm-bar-row">
                    <span class="dm-bar-name" style="font-weight:500;">${bioLabels[k] || k}</span>
                    <div class="dm-bar-bg"><div class="dm-bar-fill" style="width:${pct}%"></div></div>
                    <span class="mono" style="text-align:right;font-size:0.82rem;">${pct}%</span>
                  </div>
                `;
              })
              .join("")}
          </div>
        </div>
      </div>

      <div class="dm-card" style="margin-top:20px;">
        <div class="dm-row-between" style="margin-bottom:12px;">
          <span class="dm-label" style="margin:0;">Forehead, Cheek &amp; Under-Eye Measurements</span>
          <span class="mono" style="font-size:0.76rem;color:var(--muted);">
            ${metrics.mesh_landmarks || 0} landmarks · ${metrics.provider || "CPU"} ${metrics.precision || "ONNX"} · ${metrics.inference_ms ?? "--"} ms
          </span>
        </div>
        <div class="dm-zone-grid">
          ${
            Object.entries(regs).length
              ? Object.entries(regs)
                  .slice(0, 5)
                  .map(
                    ([rn, rm]) => `
                    <div class="dm-zone-card">
                      <strong>${rn.replace(/_/g, " ")}</strong>
                      <div>CIE L*a*b*: <span class="mono">${rm.cie_l ?? rm.lab_l_mean} / ${rm.cie_a ?? rm.lab_a_mean} / ${rm.cie_b ?? rm.lab_b_mean}</span></div>
                      <div>Shine: <span class="mono">${Math.round(rm.oiliness_ratio * 100)}%</span> · Texture: <span class="mono">${Math.round(rm.texture_score * 100)}%</span></div>
                    </div>
                  `
                  )
                  .join("")
              : `<div class="dm-muted-note">Close-up photo mode — run a 3-angle live face scan for per-zone landmark measurements.</div>`
          }
        </div>
      </div>
    </section>
  `;

  const baSlider = container.querySelector("#baSlider");
  if (baSlider) {
    baSlider.addEventListener(
      "input",
      (e) => {
        const pct = e.target.value;
        container.querySelector("#visMapImg").style.clipPath = `inset(0 0 0 ${pct}%)`;
        container.querySelector("#baDivider").style.left = `${pct}%`;
        container.querySelector("#baHandle").style.left = `${pct}%`;
      },
      { signal }
    );
  }

  const shortLabels = {
    zone_map: "ZONES",
    redness_map: "REDNESS",
    oiliness_map: "SHINE",
    skin_mask_map: "SKIN MASK",
  };
  container.querySelectorAll("[data-vismap]").forEach((btn) => {
    btn.addEventListener(
      "click",
      () => {
        container.querySelectorAll("[data-vismap]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const key = btn.dataset.vismap;
        if (maps[key]) {
          container.querySelector("#visMapImg").src = maps[key];
          container.querySelector("#baAfterLbl").textContent = shortLabels[key] || "OVERLAY";
        }
      },
      { signal }
    );
  });

  container.querySelector("#btnViewRecommendations").addEventListener(
    "click",
    () => appContext.navigate("recommendations"),
    { signal }
  );

  container.querySelector("#btnResultsNewScan").addEventListener(
    "click",
    () => appContext.resetScan(),
    { signal }
  );

  return () => {
    abortCtrl.abort();
  };
}
