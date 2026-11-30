/* ════════════════════════════════════════════════════════════════
   FORGESCAN — console controller
   1. Config & state   2. Helpers   3. Ambient (matrix, clock)
   4. Ops log          5. Boot      6. Health / status
   7. Mode switching   8. File intake   9. Viewer (ELA / split)
   10. Scan            11. Render report   12. History & export
   13. Keyboard        14. Init
   ════════════════════════════════════════════════════════════════ */
(() => {
  "use strict";

  // 1. Config & state ───────────────────────────────────────────
  const API = {
    health: "/api/health",
    passport: "/api/analyze/passport",
    image: "/api/analyze/image",
  };
  const ACCEPTED = ["image/jpeg", "image/png", "image/webp", "image/bmp", "image/tiff"];
  const MIN_SCAN_MS = 1600; // keep the scan animation readable even on fast responses

  const MODES = {
    passport: {
      kind: "// PASSPORT DOCUMENT",
      drop: "DROP PASSPORT SCAN",
      steps: [
        "Normalising document orientation",
        "Locating machine-readable zone (MRZ)",
        "Running issuing-state extractor",
        "Computing error level analysis",
        "Parsing embedded metadata",
      ],
    },
    image: {
      kind: "// PHOTOGRAPH",
      drop: "DROP PHOTO TO VERIFY",
      steps: [
        "Decoding pixel stream",
        "Computing error level analysis",
        "Probing for GAN / diffusion fingerprints",
        "Running authenticity classifier",
        "Parsing embedded metadata",
      ],
    },
  };

  const state = {
    mode: "passport",
    file: null,
    fileUrl: null,
    busy: false,
    current: null, // last report shown
    history: [], // { report, thumb }
    health: null,
    maxBytes: 15 * 1024 * 1024,
  };

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

  const el = {
    boot: $("#boot"), bootLog: $("#boot-log"),
    clock: $("#clock"), session: $("#session-id"), version: $("#app-version"),
    pillCore: $("#pill-core"), pillPassport: $("#pill-passport"), pillImage: $("#pill-image"),
    demoBanner: $("#demo-banner"),
    modes: $$(".mode"),
    targetKind: $("#target-kind"), dzTitle: $("#dz-title"), maxMb: $("#max-mb"),
    viewer: $("#viewer"), dropzone: $("#dropzone"), fileInput: $("#file-input"),
    stage: $("#stage"), stageInner: $("#stage-inner"), imgOriginal: $("#img-original"), imgEla: $("#img-ela"),
    splitHandle: $("#split-handle"), hudTl: $("#hud-tl"), hudBr: $("#hud-br"), overlay: $("#overlay"),
    viewToggle: $("#view-toggle"), btnHeat: $("#btn-heat"),
    fsName: $("#fs-name"), fsSize: $("#fs-size"), fsType: $("#fs-type"), fsDim: $("#fs-dim"),
    btnScan: $("#btn-scan"), btnClear: $("#btn-clear"), btnExport: $("#btn-export"),
    intelIdle: $("#intel-idle"), intelBody: $("#intel-body"),
    rScanId: $("#r-scan-id"), rElapsed: $("#r-elapsed"), rModelTag: $("#r-model-tag"),
    verdict: $("#verdict"),
    elaStats: $("#ela-stats"), metaFlags: $("#meta-flags"), metaExif: $("#meta-exif"), hashList: $("#hash-list"),
    terminal: $("#terminal"), btnClearLog: $("#btn-clear-log"),
    history: $("#history"), histCount: $("#hist-count"),
  };

  // 2. Helpers ──────────────────────────────────────────────────
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const pct = (x) => `${(x * 100).toFixed(1)}%`;
  const fmtBytes = (b) => (b < 1024 ? `${b} B` : b < 1048576 ? `${(b / 1024).toFixed(1)} KB` : `${(b / 1048576).toFixed(2)} MB`);
  const utcTime = () => new Date().toISOString().slice(11, 19);
  const hex = (n) => [...crypto.getRandomValues(new Uint8Array(n))].map((b) => b.toString(16).padStart(2, "0")).join("").toUpperCase();

  // 3. Ambient ──────────────────────────────────────────────────
  function startClock() {
    const tick = () => (el.clock.textContent = utcTime());
    tick();
    setInterval(tick, 1000);
  }

  function startMatrix() {
    const canvas = $("#matrix");
    if (!canvas || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const ctx = canvas.getContext("2d");
    const glyphs = "アカサタナハマヤラワ0123456789ABCDEF<>/\\|{}[]#$%&*+=".split("");
    const size = 16;
    let cols = [];
    const resize = () => {
      canvas.width = innerWidth;
      canvas.height = innerHeight;
      cols = Array(Math.ceil(canvas.width / size)).fill(0).map(() => Math.random() * -60);
    };
    resize();
    addEventListener("resize", resize);
    let last = 0;
    const draw = (t) => {
      requestAnimationFrame(draw);
      if (t - last < 55) return;
      last = t;
      ctx.fillStyle = "rgba(4, 7, 10, 0.12)";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.font = `${size - 2}px monospace`;
      const color = getComputedStyle(document.body).getPropertyValue("--accent").trim() || "#00ff9c";
      cols.forEach((y, i) => {
        ctx.fillStyle = Math.random() > 0.975 ? "#ffffff" : color;
        ctx.fillText(glyphs[(Math.random() * glyphs.length) | 0], i * size, y * size);
        cols[i] = y * size > canvas.height && Math.random() > 0.975 ? 0 : y + 1;
      });
    };
    requestAnimationFrame(draw);
  }

  // 4. Ops log ──────────────────────────────────────────────────
  const TAGS = { info: "INFO", ok: " OK ", warn: "WARN", err: "FAIL", sys: "SYS " };
  function log(msg, level = "info") {
    const line = document.createElement("div");
    line.className = `log-line ${level}`;
    line.innerHTML = `<span class="log-time">${utcTime()}</span><span class="log-tag">[${TAGS[level]}]</span><span class="log-msg"></span>`;
    line.querySelector(".log-msg").textContent = msg;
    $$(".log-cursor", el.terminal).forEach((n) => n.classList.remove("log-cursor"));
    line.classList.add("log-cursor");
    el.terminal.appendChild(line);
    while (el.terminal.children.length > 300) el.terminal.firstChild.remove();
    el.terminal.scrollTop = el.terminal.scrollHeight;
  }

  // 5. Boot ─────────────────────────────────────────────────────
  async function boot() {
    const lines = [
      "FORGESCAN BIOS v1.0 ............................ OK",
      "Mounting forensic kernel ....................... OK",
      "Loading ELA engine (JPEG re-compression) ....... OK",
      "Loading EXIF / software-signature parser ....... OK",
      "Probing detector slots ......................... OK",
      "Establishing secure session ...................  " + state.sessionId,
      "",
      "> ACCESS GRANTED. WELCOME, OPERATOR.",
    ];
    let skipped = false;
    const skip = () => (skipped = true);
    addEventListener("keydown", skip, { once: true });
    el.boot.addEventListener("click", skip, { once: true });

    for (const line of lines) {
      if (skipped) break;
      for (const ch of line) {
        if (skipped) break;
        el.bootLog.textContent += ch;
        await sleep(4);
      }
      el.bootLog.textContent += "\n";
      await sleep(70);
    }
    if (!skipped) await sleep(350);
    el.boot.classList.add("done");
    setTimeout(() => el.boot.remove(), 600);
  }

  // 6. Health / status ──────────────────────────────────────────
  function setPill(pill, stateName, label) {
    pill.dataset.state = stateName;
    pill.querySelector("b").textContent = label;
  }

  function detectorState(d) {
    if (!d) return ["err", "ERROR"];
    if (d.simulated) return ["sim", "SIMULATED"];
    return d.loaded ? ["ok", "LOADED"] : ["off", "OFFLINE"];
  }

  async function checkHealth() {
    try {
      const res = await fetch(API.health);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const h = await res.json();
      state.health = h;
      state.maxBytes = h.limits.max_upload_mb * 1024 * 1024;
      el.maxMb.textContent = h.limits.max_upload_mb;
      el.version.textContent = h.version;
      setPill(el.pillCore, "ok", "ONLINE");
      setPill(el.pillPassport, ...detectorState(h.detectors.passport));
      setPill(el.pillImage, ...detectorState(h.detectors.image));
      el.demoBanner.classList.toggle("hidden", !h.demo_mode);

      log(`Core link established · ${h.app} v${h.version} · python ${h.python}`, "ok");
      for (const [slot, d] of Object.entries(h.detectors)) {
        const [s] = detectorState(d);
        const msg = `Detector [${slot}] ${d.name} v${d.version} → ${s === "ok" ? "LOADED" : s === "sim" ? "SIMULATED" : "OFFLINE (no model plugged in)"}`;
        log(msg, s === "ok" ? "ok" : "warn");
      }
      if (h.demo_mode) log("Simulation mode active: model outputs are random.", "warn");
    } catch (err) {
      setPill(el.pillCore, "err", "NO LINK");
      setPill(el.pillPassport, "err", "UNKNOWN");
      setPill(el.pillImage, "err", "UNKNOWN");
      log(`Cannot reach backend (${err.message}). Is the server running?`, "err");
    }
  }

  // 7. Mode switching ───────────────────────────────────────────
  function setMode(mode) {
    if (state.busy || mode === state.mode && document.body.dataset.mode) return;
    state.mode = mode;
    document.body.dataset.mode = mode;
    el.modes.forEach((b) => {
      const on = b.dataset.mode === mode;
      b.classList.toggle("active", on);
      b.setAttribute("aria-selected", on);
    });
    el.targetKind.textContent = MODES[mode].kind;
    el.dzTitle.textContent = MODES[mode].drop;
    log(`Mode → ${mode === "passport" ? "PASSPORT ANALYSIS" : "PHOTO AUTHENTICITY"}`, "sys");
    resetReport();
    setView("original");
    el.viewToggle.classList.add("hidden");
  }

  // 8. File intake ──────────────────────────────────────────────
  function acceptFile(file) {
    if (state.busy || !file || !window.FS.user || document.body.dataset.view !== "scan") return;
    if (!ACCEPTED.includes(file.type) && !/\.(jpe?g|png|webp|bmp|tiff?)$/i.test(file.name)) {
      return reject(`Rejected "${file.name}": unsupported type (${file.type || "unknown"}).`);
    }
    if (file.size > state.maxBytes) {
      return reject(`Rejected "${file.name}": ${fmtBytes(file.size)} exceeds ${fmtBytes(state.maxBytes)} limit.`);
    }

    if (state.fileUrl) URL.revokeObjectURL(state.fileUrl);
    state.file = file;
    state.fileUrl = URL.createObjectURL(file);

    el.imgOriginal.onload = () => {
      const { naturalWidth: w, naturalHeight: h } = el.imgOriginal;
      el.fsDim.textContent = `${w}×${h}`;
      el.hudBr.textContent = `${w}×${h} px`;
      if (state.current) drawOverlay(state.current);
    };
    el.imgOriginal.src = state.fileUrl;
    el.imgEla.removeAttribute("src");

    el.dropzone.classList.add("hidden");
    el.stage.classList.remove("hidden");
    el.viewToggle.classList.add("hidden");
    setView("original");

    el.fsName.textContent = file.name;
    el.fsName.title = file.name;
    el.fsSize.textContent = fmtBytes(file.size);
    el.fsType.textContent = (file.type.split("/")[1] || "?").toUpperCase();
    el.fsDim.textContent = "…";
    el.hudTl.textContent = `TGT://${hex(3)}`;

    el.btnScan.disabled = false;
    el.btnClear.disabled = false;
    resetReport();
    log(`Target acquired: ${file.name} (${fmtBytes(file.size)})`, "info");
  }

  function reject(msg) {
    log(msg, "err");
    el.viewer.classList.remove("shake");
    void el.viewer.offsetWidth;
    el.viewer.classList.add("shake");
  }

  function clearTarget() {
    if (state.busy) return;
    if (state.fileUrl) URL.revokeObjectURL(state.fileUrl);
    state.file = null;
    state.fileUrl = null;
    el.fileInput.value = "";
    el.imgOriginal.removeAttribute("src");
    el.imgEla.removeAttribute("src");
    el.stage.classList.add("hidden");
    el.dropzone.classList.remove("hidden");
    el.viewToggle.classList.add("hidden");
    [el.fsName, el.fsSize, el.fsType, el.fsDim].forEach((n) => (n.textContent = "—"));
    el.btnScan.disabled = true;
    el.btnClear.disabled = true;
    resetReport();
    log("Target cleared.", "sys");
  }

  function bindIntake() {
    el.fileInput.addEventListener("change", (e) => acceptFile(e.target.files[0]));
    el.dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); el.fileInput.click(); }
    });
    // Drag & drop anywhere on the viewer
    ["dragenter", "dragover"].forEach((t) =>
      el.viewer.addEventListener(t, (e) => { e.preventDefault(); if (!state.busy) el.dropzone.classList.add("drag"); }));
    ["dragleave", "drop"].forEach((t) =>
      el.viewer.addEventListener(t, (e) => { e.preventDefault(); el.dropzone.classList.remove("drag"); }));
    el.viewer.addEventListener("drop", (e) => acceptFile(e.dataTransfer.files[0]));
    // Prevent the browser from opening files dropped outside the viewer
    ["dragover", "drop"].forEach((t) => addEventListener(t, (e) => e.preventDefault()));
    // Paste from clipboard
    addEventListener("paste", (e) => {
      const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
      if (item) acceptFile(item.getAsFile());
    });
  }

  // 9. Viewer (ELA / split) ─────────────────────────────────────
  function setView(view) {
    el.stage.dataset.view = view;
    $$(".vt", el.viewToggle).forEach((b) => b.classList.toggle("active", b.dataset.view === view));
  }

  function bindViewer() {
    $$(".vt", el.viewToggle).forEach((b) => b.addEventListener("click", () => setView(b.dataset.view)));
    el.btnHeat.addEventListener("click", () => {
      el.btnHeat.setAttribute("aria-pressed", el.btnHeat.getAttribute("aria-pressed") !== "true");
      if (state.current) drawOverlay(state.current);
    });
    let dragging = false;
    const move = (x) => {
      const r = el.stageInner.getBoundingClientRect();
      const p = Math.min(100, Math.max(0, ((x - r.left) / r.width) * 100));
      el.stageInner.style.setProperty("--split", `${p}%`);
    };
    el.stage.addEventListener("pointerdown", (e) => {
      if (el.stage.dataset.view !== "split") return;
      dragging = true;
      el.stage.setPointerCapture(e.pointerId);
      move(e.clientX);
    });
    el.stage.addEventListener("pointermove", (e) => dragging && move(e.clientX));
    el.stage.addEventListener("pointerup", () => (dragging = false));
  }

  // 10. Scan ────────────────────────────────────────────────────
  async function runScan() {
    if (state.busy || !state.file || window.FS.user?.role === "auditor") return;
    state.busy = true;
    const mode = state.mode;
    const file = state.file;

    el.btnScan.classList.add("busy");
    el.btnScan.innerHTML = `<span class="btn-glyph">◌</span> SCANNING…`;
    el.btnClear.disabled = true;
    el.viewer.classList.add("scanning");
    setView("original");
    log(`Initiating ${mode} scan on ${file.name}`, "sys");

    const form = new FormData();
    form.append("file", file);
    const request = fetch(API[mode], { method: "POST", body: form }).then(async (res) => {
      const body = await res.json().catch(() => ({}));
      if (res.status === 401) location.reload();
      if (!res.ok) throw new Error(body.detail || `HTTP ${res.status}`);
      return body;
    });

    // Narrate pipeline stages while the request runs
    const steps = MODES[mode].steps;
    const narrate = (async () => {
      for (const s of steps) {
        log(`${s}…`, "info");
        await sleep(MIN_SCAN_MS / steps.length);
      }
    })();

    try {
      const [report] = await Promise.all([request, narrate]);
      log(`Scan ${report.scan_id} complete${report.elapsed_ms ? ` in ${report.elapsed_ms} ms` : ""}`, "ok");
      if (report.received) {
        log("Submitted. The result is reserved for analysts.", "ok");
      } else {
        summarise(report);
        renderReport(report);
        addHistory(report, file);
      }
    } catch (err) {
      log(`Scan failed: ${err.message}`, "err");
      reject("Analysis aborted.");
    } finally {
      state.busy = false;
      el.viewer.classList.remove("scanning");
      el.btnScan.classList.remove("busy");
      el.btnScan.innerHTML = `<span class="btn-glyph">▶</span> EXECUTE SCAN <span class="kbd">ENTER</span>`;
      el.btnClear.disabled = false;
    }
  }

  function summarise(r) {
    if (r.mode === "passport") {
      if (r.country) log(`Issuing state: ${r.country.name} [${r.country.code}] @ ${pct(r.country.confidence)}`, r.model.simulated ? "warn" : "ok");
      else if (r.mrz && r.mrz.found === false) log("No MRZ found on this image.", "warn");
      else log("Country extraction skipped: passport model offline.", "warn");
      const m = r.mrz;
      if (m?.fields) {
        log(`MRZ: ${m.fields.surname} / ${m.fields.given_names} · No. ${m.fields.passport_number} · ${m.valid ? "all check digits valid" : "CHECK DIGITS FAILED"}`, m.valid ? "ok" : "err");
        for (const line of m.mrz_lines || []) log(`  ${line}`, "sys");
        for (const w of m.warnings || []) log(w, "warn");
        for (const c of m.document_checks?.checks || []) {
          if (c.status === "fail") log(`${c.label}: ${c.detail}`, "err");
          else if (c.status === "warn") log(`${c.label}: ${c.detail}`, "warn");
        }
      }
    } else {
      const a = r.authenticity;
      if (a) {
        const x = a.extra || {};
        if (x.preprocessing) log(`Preprocess: ${x.preprocessing.strategy} · crop ${x.preprocessing.crop_size.join("×")} → 256² · face=${x.preprocessing.face_detected ? "yes" : "no"}`, "info");
        if (x.per_model) for (const [n, sc] of Object.entries(x.per_model)) log(`  ${n}: real ${pct(sc.AUTHENTIC)} · ai ${pct(sc.AI_GENERATED)} · ps ${pct(sc.MANIPULATED)}`, "sys");
        for (const w of x.warnings || []) log(w, "warn");
        log(`Verdict: ${a.verdict} · ${a.verdict === "AUTHENTIC" ? "confidence" : "risk"} ${pct(a.confidence)}`, a.verdict === "AUTHENTIC" ? "ok" : "warn");
      } else log("Classification skipped: authenticity model offline.", "warn");
    }
    for (const f of r.forensics.metadata.flags) log(f.message, f.level === "warn" ? "warn" : "info");
  }

  // 11. Render report ───────────────────────────────────────────
  function resetReport() {
    state.current = null;
    el.overlay.innerHTML = "";
    el.intelBody.classList.add("hidden");
    el.intelIdle.classList.remove("hidden");
    el.btnExport.disabled = true;
    $$(".h-item", el.history).forEach((n) => n.classList.remove("active"));
  }

  function meter(label, value, cls = "") {
    return `
      <div class="meter ${cls}">
        <div class="meter-head"><span>${esc(label)}</span><b>${pct(value)}</b></div>
        <div class="meter-track"><div class="meter-fill" data-w="${(value * 100).toFixed(2)}"></div></div>
      </div>`;
  }

  function offlineCard(what, envVar, loadError) {
    const help = loadError
      ? `<p class="offline-help">The model files were found but failed to load: <code>${esc(loadError)}</code>. Fix it and restart the server (full traceback in the server console).</p>`
      : `<p class="offline-help">Integrate a model in <code>app/detectors/</code> and set <code>${esc(envVar)}</code>. See README › “Plugging in a model”.</p>`;
    return {
      cls: "v-off",
      html: `
        <span class="verdict-stamp">NO MODEL</span>
        <div class="verdict-label">${esc(what)}</div>
        <div class="verdict-main">MODEL OFFLINE</div>
        <div class="verdict-sub">Upload received and forensic layers completed. ${loadError ? "The classifier for this slot crashed while loading." : "No classifier is plugged into this slot yet."}</div>
        ${help}`,
    };
  }

  function mrzDetails(m) {
    if (!m?.fields) return "";
    const f = m.fields;
    const rows = [
      ["SURNAME", f.surname], ["GIVEN NAMES", f.given_names], ["PASSPORT NO.", f.passport_number],
      ["NATIONALITY", f.nationality ? `${f.nationality}${f.nationality_name ? " · " + f.nationality_name : ""}` : "—"],
      ["DATE OF BIRTH", f.birth_date || "invalid"], ["SEX", f.sex], ["DATE OF EXPIRY", f.expiry_date || "invalid"],
      ["DOCUMENT TYPE", f.document_type], ...(f.personal_number ? [["PERSONAL NO.", f.personal_number]] : []),
    ];
    const expired = f.expiry_date && f.expiry_date < new Date().toISOString().slice(0, 10);
    return `
      ${m.warnings?.length ? `<ul class="flags model-warn">${m.warnings.map((w) => `<li class="warn">${esc(w)}</li>`).join("")}</ul>` : ""}
      <div class="kv-list mrz-fields">${rows.map(([k, v]) => `<div><span class="k">${k}</span><span class="v">${esc(v || "—")}${k === "DATE OF EXPIRY" && expired ? ' <span class="tag off">EXPIRED</span>' : ""}</span></div>`).join("")}</div>
      <div class="checks">${(m.checks || []).map((c) => `<span class="chk ${c.ok ? "ok" : "bad"}">${c.ok ? "✔" : "✖"} ${esc(c.label)}</span>`).join("")}</div>
      ${docChecks(m.document_checks)}
      <pre class="mrz-lines">${(m.mrz_lines || []).map(esc).join("\n")}</pre>
      <div class="mi-tags"><span class="tag">${esc((m.device || "").toUpperCase())}</span><span class="tag">${esc(m.inference_ms)} ms</span>
        <span class="tag">LINE CONF ${pct(m.line_confidence || 0)}</span><span class="tag">DET CONF ${pct(m.detector_confidence || 0)}</span></div>
      ${prepDetails(m.preprocessing)}`;
  }

  const DOC_STATUS = { pass: ["ok", "✔"], warn: ["warn", "!"], fail: ["bad", "✖"], skip: ["skip", "–"] };

  function docChecks(dc) {
    if (!dc) return "";
    const rows = (dc.checks || []).map((c) => {
      const [cls, icon] = DOC_STATUS[c.status] || DOC_STATUS.skip;
      return `<div class="doc-check ${cls}"><span class="chk ${cls}">${icon} ${esc(c.label)}</span><span class="dc-detail">${esc(c.detail)}</span></div>`;
    }).join("");
    const viz = (dc.printed_zone || []).map((x) =>
      `<span class="chk ${x.found ? "ok" : "warn"}" title="MRZ value: ${esc(x.mrz)}">${x.found ? "✔" : "?"} ${esc(x.label)}</span>`).join("");
    return `
      <div class="doc-checks">
        <div class="k">DOCUMENT CHECKS · ${esc((dc.summary || "").toUpperCase())}${dc.ms != null ? ` · ${esc(dc.ms)} ms` : ""}</div>
        ${rows}
        ${viz ? `<div class="checks viz-fields"><span class="k">PRINTED ZONE</span>${viz}</div>` : ""}
      </div>`;
  }

  const PREP_LABEL = {
    original: "Original upload (resolution-normalised)",
    illumination: "Shadow / exposure correction (flat-field + CLAHE)",
    document: "Passport page detected and perspective-rectified",
    sharpen: "Sharpened for a soft / blurred capture",
    rotate90: "Rotated 90° clockwise",
    rotate270: "Rotated 90° counter-clockwise",
  };

  function prepDetails(p) {
    if (!p) return "";
    const q = p.quality || {};
    const tries = (p.attempts || []).map((a) =>
      `<span class="tag ${a.found ? (a.valid_score === 1 ? "ok" : "") : "off"}" title="${esc(a.ms)} ms">${esc(a.variant.toUpperCase())} ${a.found ? pct(a.valid_score) : "—"}</span>`).join("");
    return `
      <div class="model-input">
        <div class="mi-text">
          <div class="k">PREPROCESSING · ${esc(p.original_size?.join("×"))} → ${esc(p.working_size?.join("×"))} · ${esc(p.total_ms)} ms</div>
          <div class="mi-strategy">${esc(PREP_LABEL[p.variant] || p.variant || "—")}${p.fused ? " · fields fused across readings" : ""}</div>
          <div class="mi-tags">${tries}</div>
          <div class="mi-tags">
            <span class="tag">BRIGHT ${esc(q.brightness)}</span><span class="tag">CONTRAST ${esc(q.contrast)}</span>
            <span class="tag">SHARP ${esc(q.sharpness)}</span><span class="tag">GLARE ${pct(q.glare || 0)}</span>
          </div>
        </div>
      </div>`;
  }

  function passportCard(r) {
    // model loaded and ran but returned nothing → it's "no MRZ", never "offline"
    if (!r.country && ((r.mrz && r.mrz.found === false) || r.model?.loaded)) {
      return {
        cls: "v-warn",
        html: `
          <span class="verdict-stamp">NO MRZ</span>
          <div class="verdict-label">MACHINE READABLE ZONE</div>
          <div class="verdict-main">NO MRZ DETECTED</div>
          <div class="verdict-sub">The two MRZ lines at the bottom of the passport photo page were not found. Upload the photo page, flat and in focus, with both lines fully visible.</div>`,
      };
    }
    if (!r.country) return offlineCard("ISSUING COUNTRY", "FORGESCAN_PASSPORT_DETECTOR", r.model?.load_error);
    const c = r.country;
    const m = r.mrz;
    const invalid = m?.fields && !m.valid;
    const dc = m?.document_checks;
    const docFail = dc?.summary === "fail", docWarn = dc?.summary === "warn";
    const stamp = r.model.simulated ? "SIMULATED" : dc?.specimen ? "SPECIMEN" : invalid ? "CHECK FAILED"
      : docFail ? "DOC CHECKS FAILED" : docWarn ? "REVIEW" : m?.fields ? "MRZ VALID" : c.known ? "EXTRACTED" : "UNRESOLVED";
    return {
      cls: invalid || docFail ? "v-bad" : docWarn || !c.known ? "v-warn" : "v-ok",
      html: `
        <span class="verdict-stamp">${stamp}</span>
        ${dc?.specimen ? `<div class="verdict-sub specimen-note">Specimen or sample document: not a real passport.</div>` : ""}
        <div class="verdict-label">ISSUING COUNTRY</div>
        <div class="country-row">
          <span class="flag" aria-hidden="true">${esc(c.flag)}</span>
          <div>
            <div class="verdict-main">${esc(c.name.toUpperCase())}</div>
            <div class="verdict-sub"><span class="iso">${esc(c.code)}</span>ICAO 9303 issuing-state code</div>
          </div>
        </div>
        ${meter("EXTRACTION CONFIDENCE", c.confidence)}
        ${mrzDetails(m)}`,
    };
  }

  const VERDICT_STYLE = {
    AUTHENTIC: { cls: "v-ok", title: "AUTHENTIC", sub: "No manipulation detected." },
    MANIPULATED: { cls: "v-bad", title: "PHOTOSHOPPED", sub: "Edited / spliced regions likely present." },
    AI_GENERATED: { cls: "v-ai", title: "AI-GENERATED", sub: "Synthetic image (GAN / diffusion) likely." },
  };

  const SCORE_ORDER = ["AUTHENTIC", "MANIPULATED", "AI_GENERATED"];
  const SCORE_LABEL = { AUTHENTIC: "REAL", MANIPULATED: "PHOTOSHOPPED", AI_GENERATED: "AI-GENERATED" };
  const STRATEGY_LABEL = {
    face_crop: "Face detected in a wide shot → square crop around the face (35% margin)",
    face_square: "Face detected → square crop centred on the face",
    as_is: "Image already square and face-framed → used as-is",
    center_square: "No face found → square centre crop",
  };
  const sortScores = (obj) => Object.entries(obj || {}).sort((x, y) => SCORE_ORDER.indexOf(x[0]) - SCORE_ORDER.indexOf(y[0]));

  function modelDetails(a) {
    const x = a.extra || {};
    const prep = x.preprocessing;
    const parts = [];

    if (x.warnings?.length) {
      parts.push(`<ul class="flags model-warn">${x.warnings.map((w) => `<li class="warn">${esc(w)}</li>`).join("")}</ul>`);
    }
    if (x.model_input || prep) {
      parts.push(`
        <div class="model-input">
          ${x.model_input ? `<img src="${esc(x.model_input)}" alt="Exact image fed to the model" />` : ""}
          <div class="mi-text">
            <div class="k">MODEL INPUT · ${prep ? `${esc(prep.crop_size[0])}×${esc(prep.crop_size[1])} → 256×256` : "256×256"}</div>
            <div class="mi-strategy">${esc(STRATEGY_LABEL[prep?.strategy] || prep?.strategy || "—")}</div>
            <div class="mi-tags">
              <span class="tag ${x.calibrated ? "ok" : "off"}">${x.calibrated ? "CALIBRATED" : "UNCALIBRATED"} T=${Number(x.temperature ?? 1).toFixed(3)}</span>
              ${x.tta ? `<span class="tag ok">TTA FLIP</span>` : ""}
              ${x.device ? `<span class="tag">${esc(x.device.toUpperCase())}</span>` : ""}
              ${x.inference_ms != null ? `<span class="tag">${esc(x.inference_ms)} ms</span>` : ""}
            </div>
          </div>
        </div>`);
    }
    if (x.per_model && Object.keys(x.per_model).length > 1) {
      const rows = Object.entries(x.per_model).map(([name, sc]) => `
        <div class="pm-row">
          <span class="pm-name">${esc(name)}</span>
          <div class="pm-bar">${sortScores(sc).map(([k, v]) => `<span class="pm-seg s-${k}" style="flex:${Math.max(v, 0.0001)}" title="${SCORE_LABEL[k]} ${pct(v)}"></span>`).join("")}</div>
          <span class="pm-val">${pct(sc.AUTHENTIC ?? 0)} real</span>
        </div>`).join("");
      parts.push(`<div class="per-model"><div class="k">ENSEMBLE MEMBERS</div>${rows}</div>`);
    }
    return parts.join("");
  }

  function imageCard(r) {
    if (!r.authenticity) return offlineCard("AUTHENTICITY VERDICT", "FORGESCAN_IMAGE_DETECTOR", r.model?.load_error);
    const a = r.authenticity;
    const s = VERDICT_STYLE[a.verdict] || { cls: "v-warn", title: a.verdict, sub: "" };
    const scores = sortScores(a.scores);
    const authentic = a.verdict === "AUTHENTIC";
    const threshold = a.extra?.threshold;
    return {
      cls: s.cls,
      html: `
        <span class="verdict-stamp">${r.model.simulated ? "SIMULATED" : authentic ? "CLEAR" : "ALERT"}</span>
        <div class="verdict-label">AUTHENTICITY VERDICT</div>
        <div class="verdict-main">${esc(s.title)}</div>
        <div class="verdict-sub">${esc(s.sub)}${threshold != null ? ` <span class="dim">· rule: real if P(real) ≥ ${pct(threshold)}</span>` : ""}</div>
        ${meter(authentic ? "AUTHENTICITY CONFIDENCE" : "MANIPULATION RISK", a.confidence)}
        ${scores.length ? `<div class="score-list">${scores.map(([k, v]) => meter(SCORE_LABEL[k] || k, v, `s-${k}`)).join("")}</div>` : ""}
        ${modelDetails(a)}`,
    };
  }

  // Heatmap of what drove the verdict (image model, or the passport portrait check)
  function editMap(r) {
    if (String(r?.mrz?.preprocessing?.variant || "").startsWith("rotate")) return null;   // map is in the rotated page
    return (r?.authenticity || r?.portrait)?.extra?.edit_map || null;
  }

  // Canvas positioned in percent over an element showing the whole image
  function heatCanvas(map) {
    const n = map.grid.length, [x1, y1, x2, y2] = map.box, [w, h] = map.image_size;
    const c = Object.assign(document.createElement("canvas"), { width: n, height: n, className: "heat" });
    const ctx = c.getContext("2d"), px = ctx.createImageData(n, n);
    map.grid.flat().forEach((v, i) => px.data.set([255, 46, 77, Math.round(v * 1.8)], i * 4));
    ctx.putImageData(px, 0, 0);
    Object.assign(c.style, { left: `${(x1 / w) * 100}%`, top: `${(y1 / h) * 100}%`, width: `${((x2 - x1) / w) * 100}%`, height: `${((y2 - y1) / h) * 100}%` });
    return c;
  }
  Object.assign(window.FS, { editMap, heatCanvas });

  function drawHeat(r) {
    const map = editMap(r), img = el.imgOriginal;
    el.btnHeat.classList.toggle("hidden", !map);
    if (!map || el.btnHeat.getAttribute("aria-pressed") !== "true" || !img.naturalWidth) return;
    const box = el.stageInner.getBoundingClientRect();
    const scale = Math.min(box.width / img.naturalWidth, box.height / img.naturalHeight);
    const frame = document.createElement("div");
    Object.assign(frame.style, { position: "absolute", width: `${img.naturalWidth * scale}px`, height: `${img.naturalHeight * scale}px`,
      left: `${(box.width - img.naturalWidth * scale) / 2}px`, top: `${(box.height - img.naturalHeight * scale) / 2}px` });
    frame.appendChild(heatCanvas(map));
    el.overlay.prepend(frame);
  }

  // MRZ lines (rotated quads) drawn over the passport image
  function drawQuads(m) {
    const img = el.imgOriginal;
    const box = el.stageInner.getBoundingClientRect();
    const scale = Math.min(box.width / img.naturalWidth, box.height / img.naturalHeight);
    const offX = (box.width - img.naturalWidth * scale) / 2;
    const offY = (box.height - img.naturalHeight * scale) / 2;
    const k = img.naturalWidth / (m.image_size?.[0] || img.naturalWidth);
    const pts = (q) => q.map(([x, y]) => `${offX + x * k * scale},${offY + y * k * scale}`).join(" ");
    const color = m.valid ? "var(--green)" : "var(--red)";
    el.overlay.innerHTML = `<svg width="100%" height="100%" style="position:absolute;inset:0;overflow:visible">
      ${m.quads.map((q, i) => `<polygon points="${pts(q)}" fill="none" stroke="${color}" stroke-width="2" style="filter:drop-shadow(0 0 4px ${color})"/>
        <text x="${offX + q[0][0] * k * scale}" y="${offY + q[0][1] * k * scale - 5}" fill="${color}" font-size="10" letter-spacing="1.5">MRZ L${i + 1}</text>`).join("")}
    </svg>`;
  }

  // Face box + model crop drawn over the target image
  function drawOverlay(r) {
    drawBoxes(r);
    if (!el.stage.classList.contains("hidden")) drawHeat(r);
  }

  function drawBoxes(r) {
    const ov = el.overlay;
    ov.innerHTML = "";
    const img = el.imgOriginal;
    if (!img.naturalWidth || el.stage.classList.contains("hidden")) return;
    if (r?.mrz?.quads?.length) return drawQuads(r.mrz);
    const prep = r?.authenticity?.extra?.preprocessing;
    if (!prep) return;

    const box = el.stageInner.getBoundingClientRect();
    const scale = Math.min(box.width / img.naturalWidth, box.height / img.naturalHeight);
    const offX = (box.width - img.naturalWidth * scale) / 2;
    const offY = (box.height - img.naturalHeight * scale) / 2;
    const k = img.naturalWidth / prep.image_size[0]; // source coords → displayed natural coords
    const place = ([x1, y1, x2, y2], cls, label) => {
      const d = document.createElement("div");
      d.className = `ov-box ${cls}`;
      Object.assign(d.style, {
        left: `${offX + x1 * k * scale}px`, top: `${offY + y1 * k * scale}px`,
        width: `${(x2 - x1) * k * scale}px`, height: `${(y2 - y1) * k * scale}px`,
      });
      d.dataset.label = label;
      ov.appendChild(d);
    };
    const full = prep.crop_box[0] === 0 && prep.crop_box[1] === 0 && prep.crop_box[2] === prep.image_size[0] && prep.crop_box[3] === prep.image_size[1];
    if (!full) place(prep.crop_box, "ov-crop", "MODEL CROP");
    if (prep.face_box) place(prep.face_box, "ov-face", "FACE");
  }

  const LINK_LABEL = { same_file: "Same file as", near_image: "Near-identical image:", same_number: "Same passport number as", same_face: "Similar face:" };
  window.FS.linkLabel = LINK_LABEL;
  const GHOST = { match: "same person", mismatch: "different person", unclear: "could not be compared", none: "none found on this page" };
  const ADVICE = { approve: ["ok", "APPROVE"], review: ["warn", "REVIEW"], reject: ["bad", "REJECT"] };

  function riskBlock(r) {
    const k = r.risk;
    if (!k) return "";
    const [cls, text] = ADVICE[k.recommendation];
    const p = r.portrait;
    return `
      <div class="risk ${cls}">
        <div class="risk-head"><span class="risk-score">${esc(k.score)}</span><span>RISK / 100<br /><b>RECOMMENDATION: ${text}</b></span></div>
        ${k.reasons.map((x) => `<div class="risk-row"><b>+${esc(x.points)}</b><span>${esc(x.label)}${x.detail ? `<small>${esc(x.detail)}</small>` : ""}</span></div>`).join("")}
        ${k.missing_evidence.map((x) => `<div class="risk-row"><b>?</b><span>${esc(x)}</span></div>`).join("")}
        ${p?.status === "ok" ? `<div class="risk-row"><b>·</b><span>Portrait check: ${esc((VERDICT_STYLE[p.verdict] || { title: p.verdict }).title)} (${pct(p.confidence)})</span></div>` : ""}
        ${(r.links || []).map((x) => `<div class="risk-row"><b>⇄</b><span>${LINK_LABEL[x.kind] || esc(x.kind)} ${esc(x.case)}${x.other_person ? " <b>other identity</b>" : ""}</span></div>`).join("")}
        ${GHOST[r.ghost?.status] ? `<div class="risk-row"><b>·</b><span>Second portrait: ${GHOST[r.ghost.status]}${r.ghost.similarity != null ? ` (similarity ${esc(r.ghost.similarity.toFixed(2))})` : ""}</span></div>` : ""}
        <div class="risk-note">Starting rules, not validated yet (${esc(k.rules)}). An analyst decides.</div>
      </div>`;
  }

  // Verdict card + risk block; also used by the case queue (ops.js)
  function renderCard(r) {
    const card = r.mode === "passport" ? passportCard(r) : imageCard(r);
    return { cls: card.cls, html: card.html + riskBlock(r) };
  }
  window.FS.renderCard = renderCard;

  function renderReport(r) {
    state.current = r;
    el.intelIdle.classList.add("hidden");
    el.intelBody.classList.remove("hidden");
    el.btnExport.disabled = false;

    // Header
    el.rScanId.textContent = r.scan_id;
    el.rElapsed.textContent = r.elapsed_ms;
    const [ms] = detectorState(r.model);
    el.rModelTag.className = `tag ${ms}`;
    el.rModelTag.textContent = `${r.model.name} · ${ms === "ok" ? "LIVE" : ms === "sim" ? "SIM" : "OFFLINE"}`;

    // Verdict
    const card = renderCard(r);
    el.verdict.className = `verdict ${card.cls}`;
    el.verdict.innerHTML = card.html;
    requestAnimationFrame(() => requestAnimationFrame(() =>
      $$(".meter-fill", el.verdict).forEach((f) => (f.style.width = `${f.dataset.w}%`))));

    // ELA
    const ela = r.forensics.ela;
    el.elaStats.innerHTML = [
      ["RE-SAVE QUALITY", `Q${ela.quality}`],
      ["MAX ERROR", ela.max_error],
      ["MEAN ERROR", ela.mean_error],
      ["HIGH-ERROR PIXELS", pct(ela.high_error_ratio)],
    ].map(([k, v]) => `<div><span class="k">${k}</span><span class="v">${esc(v)}</span></div>`).join("");
    el.imgEla.src = ela.heatmap;
    if (state.fileUrl) el.viewToggle.classList.remove("hidden");

    // Metadata
    const meta = r.forensics.metadata;
    el.metaFlags.innerHTML = meta.flags.map((f) => `<li class="${f.level === "warn" ? "warn" : ""}">${esc(f.message)}</li>`).join("");
    const exif = Object.entries(meta.exif);
    el.metaExif.innerHTML = exif.length
      ? exif.map(([k, v]) => `<div><span class="k">${esc(k)}</span><span class="v">${esc(v)}</span></div>`).join("")
      : `<div class="empty-row">No EXIF fields recovered.</div>`;

    // Fingerprint
    const f = r.file;
    el.hashList.innerHTML = [
      ["SHA-256", f.sha256], ["MD5", f.md5], ["FILE", f.name], ["FORMAT", `${f.format} · ${f.mode}`],
      ["DIMENSIONS", `${f.width} × ${f.height} px`], ["SIZE", `${fmtBytes(f.size_bytes)} (${f.size_bytes} B)`],
      ["TIMESTAMP", r.timestamp],
    ].map(([k, v]) => `<div><span class="k">${k}</span><span class="v">${esc(v)}</span></div>`).join("");

    $$(".h-item", el.history).forEach((n) => n.classList.toggle("active", n.dataset.id === r.scan_id));
    if (el.imgOriginal.complete) drawOverlay(r);
  }

  function bindTabs() {
    $$(".tab").forEach((t) => t.addEventListener("click", () => {
      $$(".tab").forEach((x) => x.classList.toggle("active", x === t));
      $$(".tab-pane").forEach((p) => p.classList.toggle("hidden", p.dataset.pane !== t.dataset.tab));
    }));
  }

  // 12. History & export ────────────────────────────────────────
  function historyBadge(r) {
    if (r.mode === "passport") {
      if (r.country) return [r.country.code + (r.mrz?.fields && !r.mrz.valid ? " ✖" : ""), r.mrz?.fields && !r.mrz.valid ? "bad" : "cy"];
      return r.mrz?.found === false ? ["NO MRZ", "off"] : ["NO MODEL", "off"];
    }
    if (!r.authenticity) return ["NO MODEL", "off"];
    return { AUTHENTIC: ["REAL", "ok"], MANIPULATED: ["EDITED", "bad"], AI_GENERATED: ["AI", "ai"] }[r.authenticity.verdict] || [r.authenticity.verdict, "off"];
  }

  function addHistory(report, file) {
    // Each entry owns its thumbnail URL so it survives "clear" and new uploads
    state.history.unshift({ report, file, url: file ? URL.createObjectURL(file) : "" });
    if (state.history.length > 50) {
      const old = state.history.pop();
      if (old.url) URL.revokeObjectURL(old.url);
    }
    renderHistory();
  }

  function renderHistory() {
    el.histCount.textContent = `[${state.history.length}]`;
    if (!state.history.length) {
      el.history.innerHTML = `<li class="history-empty">No scans in this session.</li>`;
      return;
    }
    el.history.innerHTML = "";
    for (const { report: r, url } of state.history) {
      const [badge, cls] = historyBadge(r);
      const li = document.createElement("li");
      li.className = "h-item";
      li.dataset.id = r.scan_id;
      li.tabIndex = 0;
      li.innerHTML = `
        <img alt="" />
        <div class="h-main">
          <div class="h-id">${esc(r.scan_id)} <span class="dim">· ${r.mode === "passport" ? "PSP" : "IMG"}</span></div>
          <div class="h-file"></div>
        </div>
        <span class="h-res ${cls}">${esc(badge)}</span>`;
      li.querySelector("img").src = url || r.forensics.ela.heatmap;
      li.querySelector(".h-file").textContent = r.file.name;
      li.addEventListener("click", () => recall(r.scan_id));
      li.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.stopPropagation(); recall(r.scan_id); } });
      el.history.appendChild(li);
    }
    $$(".h-item", el.history).forEach((n) => n.classList.toggle("active", n.dataset.id === state.current?.scan_id));
  }

  function recall(scanId) {
    if (state.busy) return;
    const entry = state.history.find((h) => h.report.scan_id === scanId);
    if (!entry) return;
    const r = entry.report;
    if (r.mode !== state.mode) setMode(r.mode);
    if (entry.file) acceptFile(entry.file);
    renderReport(r);
    log(`Recalled report ${scanId}`, "sys");
  }

  function exportReport() {
    const r = state.current;
    if (!r) return;
    const clean = structuredClone(r);
    clean.forensics.ela.heatmap = "[omitted: base64 image]";
    const blob = new Blob([JSON.stringify(clean, null, 2)], { type: "application/json" });
    const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: `${r.scan_id}.json` });
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    log(`Report exported → ${r.scan_id}.json`, "ok");
  }

  // 13. Keyboard ────────────────────────────────────────────────
  function bindKeys() {
    addEventListener("keydown", (e) => {
      if (!window.FS.user || document.body.dataset.view !== "scan" || e.target.matches("input, textarea, select") || e.metaKey || e.ctrlKey || e.altKey) return;
      if (!el.boot.isConnected || el.boot.classList.contains("done")) {
        if (e.key === "1") setMode("passport");
        else if (e.key === "2") setMode("image");
        else if (e.key.toLowerCase() === "o") el.fileInput.click();
        else if (e.key === "Enter" && !e.target.matches("#dropzone, .h-item, .btn:not(#btn-scan)")) { e.preventDefault(); runScan(); }
        else if (e.key === "Escape") clearTarget();
      }
    });
  }

  // 14. Init ────────────────────────────────────────────────────
  function init() {
    state.sessionId = `${hex(2)}-${hex(2)}`;
    el.session.textContent = state.sessionId;

    el.modes.forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
    el.btnScan.addEventListener("click", runScan);
    el.btnClear.addEventListener("click", clearTarget);
    el.btnExport.addEventListener("click", exportReport);
    el.btnClearLog.addEventListener("click", () => { el.terminal.innerHTML = ""; log("Log cleared.", "sys"); });

    bindIntake();
    bindViewer();
    bindTabs();
    addEventListener("resize", () => state.current && drawOverlay(state.current));
    bindKeys();
    startClock();
    startMatrix();

    setMode("passport");
    log(`Session ${state.sessionId} opened.`, "sys");
    boot();
    window.FS.ready.then(checkHealth);
  }

  init();
})();
