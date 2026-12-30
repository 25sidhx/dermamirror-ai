import { analyzeMultiviewStream, analyzeSingle } from "../api.js";

const PIPELINE_STAGES = [
  {
    key: "decoding",
    label: "Validating & decoding 3-view captures",
    percent: 10,
  },
  {
    key: "front_mesh",
    label: "Extracting Front 468-point face mesh",
    percent: 22,
  },
  {
    key: "left_mesh",
    label: "Extracting Left profile mesh",
    percent: 35,
  },
  {
    key: "right_mesh",
    label: "Extracting Right profile mesh",
    percent: 48,
  },
  {
    key: "biomarkers",
    label: "Computing optical CV biomarkers & region measurements",
    percent: 62,
  },
  {
    key: "onnx_inference",
    label: "Running INT8 ONNX multi-view skin inference",
    percent: 78,
  },
  {
    key: "visual_maps",
    label: "Generating facial zone, redness & oiliness maps",
    percent: 90,
  },
  {
    key: "recommendations",
    label: "Building personalized AM/PM skincare routine",
    percent: 96,
  },
];

export function mount(container, appContext) {
  const { camera } = appContext;
  camera.stop();
  appContext.setCameraStatus("warn", "Camera Standby", false);

  const initialState = appContext.getState();
  const isSingleMode =
    initialState.analysisMode === "single" &&
    Boolean(initialState.uploadedPhoto?.file);

  const abortCtrl = new AbortController();
  const { signal } = abortCtrl;

  container.innerHTML = `
    <section class="screen-view analysis-wrap" aria-label="Skin Analysis Processing">
      <div id="analysisCard" class="analysis-card">
        <div class="analysis-header">
          <div id="orbScanner" class="orb-scanner" aria-hidden="true">
            <div class="orb-ring"></div>
            <span id="analysisPct" class="orb-pct">0%</span>
          </div>

          <div class="analysis-title-group">
            <h1 class="serif analysis-title">Analyzing Your Skin Profile</h1>
            <p id="analysisActiveLabel" class="analysis-active-label">
              Initializing optical and neural pipeline...
            </p>
          </div>
        </div>

        <div
          id="analysisProgressBar"
          class="progress-track"
          role="progressbar"
          aria-label="Skin scan processing progress"
          aria-valuemin="0"
          aria-valuemax="100"
          aria-valuenow="0"
        >
          <div id="analysisProgressFill" class="progress-fill" style="width: 0%"></div>
        </div>

        <div id="analysisThumbs" class="analysis-thumbs ${isSingleMode ? "single" : ""}"></div>

        <ol id="stageChecklist" class="stage-list" aria-label="Pipeline Stages"></ol>

        <div id="analysisErrorBox" class="analysis-error" role="alert" hidden>
          <p class="analysis-error-title">Analysis Could Not Complete</p>
          <p id="analysisErrorDetail" class="analysis-error-detail"></p>
          <div class="analysis-error-actions">
            <button id="btnRetryAnalysis" class="btn btn-primary" type="button">
              Retry Analysis
            </button>
            <button id="btnRetakeScans" class="btn btn-ghost" type="button" ${isSingleMode ? "hidden" : ""}>
              Retake Scans
            </button>
            <button id="btnAbortNewScan" class="btn btn-ghost" type="button">
              Start New Scan
            </button>
          </div>
        </div>
      </div>
    </section>
  `;

  const cardEl = container.querySelector("#analysisCard");
  const orbEl = container.querySelector("#orbScanner");
  const pctEl = container.querySelector("#analysisPct");
  const activeLabelEl = container.querySelector("#analysisActiveLabel");
  const progressBarEl = container.querySelector("#analysisProgressBar");
  const progressFillEl = container.querySelector("#analysisProgressFill");
  const thumbsEl = container.querySelector("#analysisThumbs");
  const checklistEl = container.querySelector("#stageChecklist");
  const errorBoxEl = container.querySelector("#analysisErrorBox");
  const errorDetailEl = container.querySelector("#analysisErrorDetail");
  const btnRetry = container.querySelector("#btnRetryAnalysis");
  const btnRetake = container.querySelector("#btnRetakeScans");
  const btnNewScan = container.querySelector("#btnAbortNewScan");

  let isMounted = true;
  let inFlight = false;
  let runAbort = null;
  let maxPercent = 0;

  function renderThumbnails() {
    const { captures, uploadedPhoto, preferences } = appContext.getState();
    thumbsEl.replaceChildren();

    if (isSingleMode && uploadedPhoto?.objectUrl) {
      const item = document.createElement("div");
      item.className = "analysis-thumb";
      item.innerHTML = `
        <img src="${uploadedPhoto.objectUrl}" alt="Uploaded face photo" />
        <div class="analysis-thumb-beam" aria-hidden="true"></div>
        <span class="analysis-thumb-cap">Uploaded Photo</span>
      `;
      thumbsEl.appendChild(item);
      return;
    }

    const viewLabels = { front: "Front", left: "Left", right: "Right" };
    for (const view of ["front", "left", "right"]) {
      const cap = captures[view];
      const item = document.createElement("div");
      item.className = "analysis-thumb";

      if (cap?.objectUrl) {
        const img = document.createElement("img");
        img.src = cap.objectUrl;
        img.alt = `${viewLabels[view]} capture`;
        img.classList.toggle("mirrored", Boolean(preferences.mirrored));
        item.appendChild(img);
      }

      const beam = document.createElement("div");
      beam.className = "analysis-thumb-beam";
      beam.setAttribute("aria-hidden", "true");
      item.appendChild(beam);

      const capBadge = document.createElement("span");
      capBadge.className = "analysis-thumb-cap";
      capBadge.textContent = viewLabels[view];
      item.appendChild(capBadge);

      thumbsEl.appendChild(item);
    }
  }

  function renderStageChecklist(activeStageKey = null, failedStageKey = null, allDone = false) {
    checklistEl.replaceChildren();
    const activeIdx = PIPELINE_STAGES.findIndex((s) => s.key === activeStageKey);

    PIPELINE_STAGES.forEach((stage, idx) => {
      const li = document.createElement("li");
      let status = "pending";
      let marker = String(idx + 1);

      if (allDone) {
        status = "done";
        marker = "✓";
      } else if (failedStageKey && stage.key === failedStageKey) {
        status = "error";
        marker = "!";
      } else if (activeIdx >= 0) {
        if (idx < activeIdx) {
          status = "done";
          marker = "✓";
        } else if (idx === activeIdx) {
          status = "active";
          marker = String(idx + 1);
        }
      }

      li.className = `stage-item ${status}`;
      li.innerHTML = `<span class="stage-marker" aria-hidden="true">${marker}</span><span></span>`;
      li.lastElementChild.textContent = stage.label;
      checklistEl.appendChild(li);
    });
  }

  function setProgress(percent, label) {
    maxPercent = Math.max(maxPercent, Math.min(100, Math.round(percent || 0)));
    pctEl.textContent = `${maxPercent}%`;
    progressFillEl.style.width = `${maxPercent}%`;
    progressBarEl.setAttribute("aria-valuenow", String(maxPercent));
    if (label) {
      activeLabelEl.textContent = label;
    }
  }

  async function runAnalysis() {
    if (!isMounted || inFlight) return;
    inFlight = true;
    maxPercent = 0;

    if (runAbort) {
      runAbort.abort();
    }
    runAbort = new AbortController();
    const combinedSignal = AbortSignal.any
      ? AbortSignal.any([signal, runAbort.signal])
      : runAbort.signal;

    cardEl.classList.remove("has-error");
    orbEl.classList.remove("paused");
    errorBoxEl.hidden = true;
    setProgress(2, "Connecting to local AI inference engine...");
    let currentStageKey = "decoding";
    renderStageChecklist(currentStageKey, null, false);

    try {
      const { captures, uploadedPhoto, preferences } = appContext.getState();
      let result;

      if (isSingleMode && uploadedPhoto?.file) {
        setProgress(15, "Decoding photo and extracting face landmarks...");
        renderStageChecklist("front_mesh", null, false);
        result = await analyzeSingle(uploadedPhoto.file, preferences, combinedSignal);
      } else {
        result = await analyzeMultiviewStream(
          captures,
          preferences,
          (evt) => {
            if (!isMounted) return;
            if (evt.type === "progress") {
              currentStageKey = evt.stage || currentStageKey;
              setProgress(evt.percent ?? maxPercent, evt.label);
              renderStageChecklist(currentStageKey, null, false);
            } else if (evt.type === "complete") {
              setProgress(100, "Analysis complete");
              renderStageChecklist(null, null, true);
            }
          },
          combinedSignal
        );
      }

      if (!isMounted || combinedSignal.aborted) return;

      setProgress(100, "Analysis complete");
      renderStageChecklist(null, null, true);
      appContext.setAnalysisResult(result);
      appContext.navigate("results");
    } catch (err) {
      if (!isMounted || err?.isAborted || err?.name === "AbortError") {
        return;
      }
      cardEl.classList.add("has-error");
      orbEl.classList.add("paused");
      renderStageChecklist(null, currentStageKey, false);
      activeLabelEl.textContent = "Processing interrupted";
      errorDetailEl.textContent =
        err?.detail || err?.message || "Unexpected error while analyzing captures.";
      errorBoxEl.hidden = false;
    } finally {
      inFlight = false;
    }
  }

  btnRetry.addEventListener(
    "click",
    () => {
      runAnalysis();
    },
    { signal }
  );

  btnRetake.addEventListener(
    "click",
    () => {
      if (runAbort) runAbort.abort();
      appContext.navigate("scan");
    },
    { signal }
  );

  btnNewScan.addEventListener(
    "click",
    () => {
      if (runAbort) runAbort.abort();
      appContext.resetScan();
    },
    { signal }
  );

  renderThumbnails();
  renderStageChecklist("decoding", null, false);
  runAnalysis();

  return () => {
    isMounted = false;
    if (runAbort) runAbort.abort();
    abortCtrl.abort();
  };
}
