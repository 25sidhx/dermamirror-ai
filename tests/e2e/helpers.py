"""Opaque-box E2E test helpers for DermaMirror AI.

All selectors rely strictly on accessible roles, visible text, semantic HTML,
and bounding-box geometry — zero coupling to private internal IDs or JS globals.
"""

from __future__ import annotations

import re
import time

from playwright.sync_api import Page, expect


def set_mock_camera_view(page: Page, view_name: str, settle_ms: int = 180) -> None:
    """Switch the simulated webcam canvas feed to one of front/left/right/dark/blurry/blank."""
    page.evaluate("async (name) => { await window.__setMockCameraView(name); }", view_name)
    if settle_ms > 0:
        page.wait_for_timeout(settle_ms)


def set_mock_camera_mirrored(page: Page, mirrored: bool = True, settle_ms: int = 120) -> None:
    """Toggle horizontal pixel mirroring on the simulated webcam canvas."""
    page.evaluate("(flag) => { window.__setMockCameraMirrored(flag); }", mirrored)
    if settle_ms > 0:
        page.wait_for_timeout(settle_ms)


def deny_mock_camera(page: Page, denied: bool = True) -> None:
    """Configure simulated navigator.mediaDevices.getUserMedia to reject with NotAllowedError."""
    page.evaluate("(flag) => { window.__denyMockCamera(flag); }", denied)


def set_mock_video_devices(page: Page, devices: list[dict]) -> None:
    """Override simulated enumerateDevices() videoinput list."""
    page.evaluate("(devs) => { window.__setMockVideoDevices(devs); }", devices)


def wait_for_live_video(
    page: Page,
    timeout_ms: int = 10000,
    require_non_black: bool = False,
) -> dict:
    """Wait until a visible <video> has live dimensions, readyState >= 2, and optional non-black pixels."""
    deadline = time.monotonic() + (timeout_ms / 1000.0)
    last_state: dict = {}
    while time.monotonic() < deadline:
        last_state = page.evaluate(
            """(checkPixels) => {
                const videos = Array.from(document.querySelectorAll("video"));
                const v = videos.find((el) => {
                    const st = window.getComputedStyle(el);
                    return st.display !== "none" && st.visibility !== "hidden";
                }) || videos[0];
                if (!v) return { found: false };
                const w = v.videoWidth || 0;
                const h = v.videoHeight || 0;
                const rs = v.readyState || 0;
                const hasStream = Boolean(v.srcObject);
                let nonBlack = !checkPixels;
                let centerPixel = null;
                if (checkPixels && w > 0 && h > 0 && rs >= 2) {
                    const c = document.createElement("canvas");
                    c.width = w;
                    c.height = h;
                    const cx = c.getContext("2d");
                    cx.drawImage(v, 0, 0, w, h);
                    const p = cx.getImageData(Math.floor(w / 2), Math.floor(h / 2), 1, 1).data;
                    centerPixel = [p[0], p[1], p[2], p[3]];
                    nonBlack = (p[0] + p[1] + p[2]) > 0;
                }
                return {
                    found: true,
                    width: w,
                    height: h,
                    readyState: rs,
                    hasStream,
                    nonBlack,
                    centerPixel,
                };
            }""",
            require_non_black,
        )
        if (
            last_state.get("found")
            and last_state.get("hasStream")
            and last_state.get("width", 0) > 0
            and last_state.get("height", 0) > 0
            and last_state.get("readyState", 0) >= 2
            and last_state.get("nonBlack")
        ):
            return last_state
        page.wait_for_timeout(100)
    raise AssertionError(f"Live <video> did not become ready within {timeout_ms}ms: {last_state}")


def assert_no_horizontal_overflow(page: Page) -> None:
    """Assert document does not overflow horizontally at current viewport."""
    info = page.evaluate(
        """() => {
            const doc = document.documentElement;
            const cw = doc.clientWidth;
            const sw = doc.scrollWidth;
            const offenders = [];
            if (sw > cw) {
                for (const el of document.querySelectorAll("*")) {
                    const r = el.getBoundingClientRect();
                    if (r.width > 0 && r.right > cw + 1) {
                        offenders.push({
                            tag: el.tagName,
                            id: el.id || "",
                            cls: typeof el.className === "string" ? el.className.slice(0, 60) : "",
                            right: Math.round(r.right),
                            cw,
                        });
                        if (offenders.length >= 10) break;
                    }
                }
            }
            return { scrollWidth: sw, clientWidth: cw, offenders };
        }"""
    )
    assert info["scrollWidth"] <= info["clientWidth"], (
        f"Horizontal overflow detected: scrollWidth={info['scrollWidth']} > "
        f"clientWidth={info['clientWidth']}. Offenders: {info['offenders']}"
    )


def assert_no_overlapping_controls(page: Page, tolerance_px: float = 2.0) -> None:
    """Assert no two visible interactive controls overlap beyond tolerance_px."""
    result = page.evaluate(
        """(tol) => {
            const selector = 'button, a[href], input:not([type="hidden"]), select, textarea, label:has(input[type="file"]), [role="button"], [role="tab"]';
            const raw = Array.from(document.querySelectorAll(selector));
            const items = [];
            for (const el of raw) {
                const st = window.getComputedStyle(el);
                if (
                    st.display === "none" ||
                    st.visibility === "hidden" ||
                    parseFloat(st.opacity || "1") <= 0 ||
                    st.pointerEvents === "none"
                ) {
                    continue;
                }
                let hiddenByAncestor = false;
                let anc = el.parentElement;
                while (anc && anc !== document.documentElement) {
                    const ast = window.getComputedStyle(anc);
                    if (
                        ast.display === "none" ||
                        ast.visibility === "hidden" ||
                        parseFloat(ast.opacity || "1") <= 0
                    ) {
                        hiddenByAncestor = true;
                        break;
                    }
                    anc = anc.parentElement;
                }
                if (hiddenByAncestor) {
                    continue;
                }
                if (el.offsetParent === null && st.position !== "fixed") {
                    continue;
                }
                const r = el.getBoundingClientRect();
                if (r.width <= 1 || r.height <= 1) continue;
                items.push({ el, rect: r, label: (el.innerText || el.getAttribute("aria-label") || el.id || el.tagName).trim().slice(0, 50) });
            }
            const overlaps = [];
            for (let i = 0; i < items.length; i++) {
                for (let j = i + 1; j < items.length; j++) {
                    const a = items[i];
                    const b = items[j];
                    if (a.el.contains(b.el) || b.el.contains(a.el)) continue;
                    const ix = Math.min(a.rect.right, b.rect.right) - Math.max(a.rect.left, b.rect.left);
                    const iy = Math.min(a.rect.bottom, b.rect.bottom) - Math.max(a.rect.top, b.rect.top);
                    if (ix > tol && iy > tol) {
                        overlaps.push({
                            a: a.label,
                            b: b.label,
                            ix: Math.round(ix),
                            iy: Math.round(iy),
                        });
                    }
                }
            }
            return { count: items.length, overlaps };
        }""",
        tolerance_px,
    )
    assert not result["overlaps"], (
        f"Overlapping interactive controls detected ({len(result['overlaps'])} pairs): {result['overlaps']}"
    )


def assert_all_visible_images_loaded(page: Page) -> None:
    """Assert every visible <img> has finished loading with naturalWidth > 0."""
    broken = page.evaluate(
        """() => {
            const bad = [];
            for (const img of document.querySelectorAll("img")) {
                const st = window.getComputedStyle(img);
                if (st.display === "none" || st.visibility === "hidden") continue;
                const r = img.getBoundingClientRect();
                if (r.width <= 0 || r.height <= 0) continue;
                if (!img.complete || img.naturalWidth <= 0) {
                    bad.push({
                        src: (img.getAttribute("src") || "").slice(0, 120),
                        alt: img.getAttribute("alt") || "",
                        complete: img.complete,
                        naturalWidth: img.naturalWidth,
                    });
                }
            }
            return bad;
        }"""
    )
    assert not broken, f"Broken visible <img> elements found: {broken}"


def assert_scan_first_dom_clean(page: Page) -> None:
    """Assert zero Results/Recommendations/Analytics nodes exist in the DOM (not merely hidden)."""
    violations = page.evaluate(
        """() => {
            const found = [];
            if (!document.body) return found;

            // Clone body and strip <script> / <style> so inline code/CSS never causes false positives,
            // while still inspecting hidden DOM elements (display:none / visibility:hidden).
            const clone = document.body.cloneNode(true);
            for (const el of clone.querySelectorAll("script, style")) {
                el.remove();
            }
            const clonedText = clone.textContent || "";
            const clonedHtml = clone.innerHTML || "";

            if (/₹\\s*\\d+/.test(clonedText) || /(?:₹|&#8377;|&#x20b9;)\\s*\\d+/i.test(clonedHtml)) {
                found.push("INR price token found in DOM");
            }
            if (document.querySelectorAll('img[src^="data:image/png;base64,"]').length > 0) {
                found.push("QR PNG data URI <img> found in DOM");
            }
            if (document.querySelectorAll('img[alt*="QR" i]').length > 0) {
                found.push("QR <img> alt attribute found in DOM");
            }

            const forbiddenSelectors = [
                '[id*="radar" i]',
                '[class*="radar" i]',
                '[aria-label*="radar" i]',
                '[class*="product-card" i]',
                '[data-product-id]',
                '[class*="routine-card" i]',
                '[class*="condition-card" i]',
            ];
            for (const sel of forbiddenSelectors) {
                if (document.querySelectorAll(sel).length > 0) {
                    found.push(`Forbidden pre-scan selector matched: ${sel}`);
                }
            }

            for (const gfx of document.querySelectorAll("canvas, svg")) {
                const gfxId = gfx.id || "";
                const gfxCls = gfx.getAttribute("class") || "";
                const gfxAria = gfx.getAttribute("aria-label") || "";
                const gfxRole = gfx.getAttribute("role") || "";
                const sig = `${gfxId} ${gfxCls} ${gfxAria}`;
                if (/(?:radar|chart|gauge|sparkline)/i.test(sig)) {
                    found.push(`Forbidden analytics <${gfx.tagName.toLowerCase()}> found in DOM: ${sig.trim()}`);
                } else if (gfxRole.toLowerCase() === "img" && /(?:radar|chart|gauge|sparkline)/i.test(gfxAria)) {
                    found.push(`Forbidden analytics role="img" <${gfx.tagName.toLowerCase()}> found in DOM`);
                }
            }

            // Collect readable text plus semantic accessibility attributes (excluding class/id/data-*).
            const attrTexts = [];
            for (const el of clone.querySelectorAll("[aria-label], [alt], [title]")) {
                for (const attr of ["aria-label", "alt", "title"]) {
                    const val = el.getAttribute(attr);
                    if (val) attrTexts.push(val);
                }
            }
            const searchableText = `${clonedText}\\n${attrTexts.join("\\n")}`.toLowerCase();

            const forbiddenPhrases = [
                "View Skincare Recommendations",
                "Back to Results",
                "Morning (AM)",
                "Evening (PM)",
                "AM Routine",
                "PM Routine",
                "Detected Conditions",
                "Under-Eye",
                "Left Cheek",
                "Right Cheek",
                "Skin Symmetry",
                "View Product",
                "Essential Only",
                "Optional Add-On",
            ];
            for (const phrase of forbiddenPhrases) {
                if (searchableText.includes(phrase.toLowerCase())) {
                    found.push(`Forbidden pre-scan DOM phrase: ${phrase}`);
                }
            }

            for (const badge of clone.querySelectorAll('[class*="badge" i], [class*="pill" i], [class*="tag" i]')) {
                const txt = (badge.textContent || "").trim().toLowerCase();
                if (txt === "essential" || txt === "optional") {
                    found.push(`Forbidden pre-scan badge label: ${txt}`);
                }
            }
            return found;
        }"""
    )
    assert not violations, f"Scan-first DOM gating violated: {violations}"


def assert_initial_screen_clean(page: Page) -> None:
    """Verify Initial Screen shows branding, live camera preview, Start Scan CTA, and zero post-scan DOM."""
    expect(page.get_by_text(re.compile(r"DermaMirror", re.I)).first).to_be_visible()
    start_btn = page.get_by_role("button", name=re.compile(r"start\s+(face\s+)?scan", re.I))
    expect(start_btn).to_be_visible()
    expect(start_btn).to_be_enabled()
    wait_for_live_video(page, timeout_ms=10000)
    assert_scan_first_dom_clean(page)


def click_start_scan(page: Page) -> None:
    """Click the primary Start Face Scan CTA."""
    btn = page.get_by_role("button", name=re.compile(r"start\s+(face\s+)?scan", re.I))
    expect(btn).to_be_visible()
    btn.click()


def _count_enabled_retake_buttons(page: Page) -> int:
    retake_btn = page.get_by_role("button", name=re.compile(r"\bretake\b", re.I))
    total = retake_btn.count()
    enabled = 0
    for idx in range(total):
        btn = retake_btn.nth(idx)
        try:
            if btn.is_visible() and btn.is_enabled():
                enabled += 1
        except Exception:
            pass
    return enabled


def _get_active_aria_step_text(page: Page) -> str:
    loc = page.locator('[aria-current="step"]')
    total = loc.count()
    parts: list[str] = []
    for idx in range(total):
        el = loc.nth(idx)
        try:
            if el.is_visible():
                txt = el.inner_text().strip()
                if txt:
                    parts.append(txt)
        except Exception:
            pass
    return " | ".join(parts)


def _has_visible_text(page: Page, pattern: re.Pattern[str]) -> bool:
    loc = page.get_by_text(pattern)
    total = min(loc.count(), 12)
    for idx in range(total):
        try:
            if loc.nth(idx).is_visible():
                return True
        except Exception:
            pass
    return False


def _get_visible_capture_button(page: Page):
    capture_btn = page.get_by_role(
        "button",
        name=re.compile(r"^capture(\s|$)|capture\s+(front|left|right|now)", re.I),
    )
    total = capture_btn.count()
    for idx in range(total):
        btn = capture_btn.nth(idx)
        try:
            if btn.is_visible():
                return btn
        except Exception:
            pass
    return None


def wait_for_guided_scan_screen(page: Page, timeout_ms: int = 10000) -> None:
    """Wait until the Guided 3-View Scan screen (Step 1: Front) is active and ready."""
    deadline = time.monotonic() + (timeout_ms / 1000.0)
    start_btn = page.get_by_role("button", name=re.compile(r"start\s+(face\s+)?scan", re.I))
    step1_active_pattern = re.compile(
        r"stage\s*1\s*:|step\s*1\s+of\s+3|1\s*/\s*3|center\s+your\s+face|look\s+straight",
        re.I,
    )
    step1_front_pattern = re.compile(r"\bfront\b", re.I)

    while time.monotonic() < deadline:
        start_visible = False
        try:
            start_visible = start_btn.count() > 0 and start_btn.first.is_visible()
        except Exception:
            start_visible = False

        if not start_visible:
            aria_step = _get_active_aria_step_text(page)
            has_capture_or_retake = (
                _get_visible_capture_button(page) is not None
                or page.get_by_role("button", name=re.compile(r"\bretake\b", re.I)).count() > 0
            )
            aria_is_step1 = bool(aria_step and re.search(r"(?:^|\b)(?:1|front)(?:\b|$)", aria_step, re.I))
            explicit_step1 = _has_visible_text(page, step1_active_pattern)
            if aria_is_step1 or explicit_step1 or (has_capture_or_retake and _has_visible_text(page, step1_front_pattern)):
                return
        page.wait_for_timeout(100)

    raise AssertionError(f"Guided 3-view scan screen (Step 1: Front) did not become active within {timeout_ms}ms.")


def complete_guided_3view_scan(
    page: Page,
    timeout_per_stage_ms: int = 15000,
    mirrored: bool = True,
) -> None:
    """Drive the mock camera sequentially through Front -> Left -> Right until Analysis starts."""
    set_mock_camera_mirrored(page, mirrored)
    stage_specs = [
        {
            "view": "front",
            "next_aria_re": re.compile(r"(?:2|left)", re.I),
            "next_active_re": re.compile(r"stage\s*2\s*:|step\s*2\s+of\s+3|2\s*/\s*3|turn\b.*\bleft\b", re.I),
            "is_final": False,
        },
        {
            "view": "left",
            "next_aria_re": re.compile(r"(?:3|right)", re.I),
            "next_active_re": re.compile(r"stage\s*3\s*:|step\s*3\s+of\s+3|3\s*/\s*3|turn\b.*\bright\b", re.I),
            "is_final": False,
        },
        {
            "view": "right",
            "next_aria_re": None,
            "next_active_re": re.compile(r"analyz|processing|onnx|biomarker|extracting", re.I),
            "is_final": True,
        },
    ]

    for spec in stage_specs:
        view_name = spec["view"]
        initial_retake_count = _count_enabled_retake_buttons(page)
        initial_aria_step = _get_active_aria_step_text(page)

        set_mock_camera_view(page, view_name)
        stage_start = time.monotonic()
        deadline = stage_start + (timeout_per_stage_ms / 1000.0)
        last_manual_click = 0.0
        advanced = False

        while time.monotonic() < deadline:
            if spec["is_final"]:
                analysis_visible = _has_visible_text(page, spec["next_active_re"])
                capture_btn = _get_visible_capture_button(page)
                has_progress_or_heading = (
                    page.get_by_role("progressbar").count() > 0
                    or page.get_by_role("heading", name=spec["next_active_re"]).count() > 0
                )
                if analysis_visible and (capture_btn is None or has_progress_or_heading):
                    advanced = True
                    break
            else:
                current_retake_count = _count_enabled_retake_buttons(page)
                current_aria_step = _get_active_aria_step_text(page)
                aria_advanced = bool(
                    current_aria_step
                    and current_aria_step != initial_aria_step
                    and spec["next_aria_re"].search(current_aria_step)
                )
                explicit_stage_active = _has_visible_text(page, spec["next_active_re"])
                if (
                    current_retake_count > initial_retake_count
                    or aria_advanced
                    or explicit_stage_active
                ):
                    advanced = True
                    break

            now = time.monotonic()
            # Allow auto-capture a brief window (~0.8s) to fire naturally; otherwise click Capture if enabled.
            if (now - stage_start) >= 0.8 and (now - last_manual_click) >= 1.5:
                capture_btn = _get_visible_capture_button(page)
                if capture_btn is not None and capture_btn.is_enabled():
                    capture_btn.click()
                    last_manual_click = now

            page.wait_for_timeout(150)

        assert advanced, f"Guided scan did not advance after view '{view_name}' within {timeout_per_stage_ms}ms."


def wait_for_results_screen(page: Page, timeout_ms: int = 45000) -> None:
    """Wait for the Results Screen to mount after real backend analysis completes."""
    expect(
        page.get_by_role("button", name=re.compile(r"recommendations", re.I))
    ).to_be_visible(timeout=timeout_ms)
    expect(
        page.get_by_role("button", name=re.compile(r"start\s+new\s+scan", re.I))
    ).to_be_visible(timeout=timeout_ms)


def navigate_to_recommendations(page: Page) -> None:
    """Click View Skincare Recommendations on Results Screen and wait for Screen 5."""
    btn = page.get_by_role("button", name=re.compile(r"recommendations", re.I))
    expect(btn).to_be_visible()
    btn.click()
    expect(
        page.get_by_role("button", name=re.compile(r"back\s+to\s+results", re.I))
    ).to_be_visible(timeout=10000)


def click_back_to_results(page: Page) -> None:
    """Click Back to Results on the Recommendations Screen."""
    btn = page.get_by_role("button", name=re.compile(r"back\s+to\s+results", re.I))
    expect(btn).to_be_visible()
    btn.click()


def click_start_new_scan(page: Page) -> None:
    """Click Start New Scan to reset back to the Initial Screen."""
    btn = page.get_by_role("button", name=re.compile(r"start\s+new\s+scan", re.I))
    expect(btn).to_be_visible()
    btn.click()
