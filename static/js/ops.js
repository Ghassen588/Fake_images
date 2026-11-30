/* Operations views: case queue, audit log, users. */
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const when = (iso) => (iso ? iso.slice(0, 16).replace("T", " ") : "—");
  const { api } = window.FS;
  const PAGE = 50;
  const can = (...roles) => roles.includes(window.FS.user.role);
  let offset = 0, openId = null, openReport = null;

  function fail(err) { $("ops-error").textContent = err.message; }
  async function run(fn) {
    $("ops-error").textContent = "";
    try { return await fn(); } catch (err) { fail(err); }
  }

  // ── navigation ──────────────────────────────────────────────
  function show(view) {
    document.body.dataset.view = view;
    document.querySelectorAll(".ops-tab").forEach((b) => b.classList.toggle("active", b.dataset.view === view));
    document.querySelector(".modes").classList.toggle("hidden", view !== "scan");
    document.querySelector("main.grid").classList.toggle("hidden", view !== "scan");
    $("ops").classList.toggle("hidden", view === "scan");
    ["dashboard", "cases", "rings", "audit", "users"].forEach((v) => $(`view-${v}`).classList.toggle("hidden", v !== view));
    $("ops-error").textContent = "";
    if (view === "cases") run(loadCases);
    if (view === "dashboard") run(loadDashboard);
    if (view === "rings") run(loadRings);
    if (view === "audit") run(loadAudit);
    if (view === "users") run(loadUsers);
  }

  // ── cases ───────────────────────────────────────────────────
  async function loadCases() {
    const data = await api(`/api/cases?status=${$("case-filter").value}&limit=${PAGE}&offset=${offset}`);
    $("case-rows").innerHTML = data.cases.map((c) => `
      <tr data-id="${esc(c.id)}" tabindex="0" class="${c.id === openId ? "active" : ""}">
        <td>${esc(c.id)}</td><td>${when(c.created_at)}</td>
        <td class="adv-${esc(c.recommendation)}">${esc(c.score ?? "—")} ${esc((c.recommendation || "").toUpperCase())}</td>
        <td>${esc(c.status.replace("_", " ").toUpperCase())}${c.overdue ? ' <b class="late">LATE</b>' : ""}</td>
        <td>${esc(c.assignee || "—")}</td><td>${esc(c.label || "—")}</td>
      </tr>`).join("") || `<tr><td colspan="6">No cases.</td></tr>`;
    $("case-page").textContent = data.total ? `${offset + 1}–${offset + data.cases.length} of ${data.total}` : "0";
    $("case-prev").disabled = !offset;
    $("case-next").disabled = offset + PAGE >= data.total;
  }

  async function openCase(id) {
    openId = id;
    const c = await api(`/api/cases/${id}`);
    openReport = c.report;
    const r = c.report, me = window.FS.user.username;
    const card = window.FS.renderCard({ ...r, links: [] });   // live links are listed below
    const acts = [];
    if (can("admin", "analyst")) {
      if (c.status === "open") acts.push(`<button class="btn" data-act="claim">CLAIM</button>`);
      if (c.status === "claimed" && (c.assignee === me || can("admin"))) acts.push(`<button class="btn" data-act="release">RELEASE</button>`);
    }
    const deciding = can("admin", "analyst") && c.status === "claimed" && c.assignee === me;
    const second = can("admin", "analyst") && c.status === "second_review" && c.decided_by !== me;
    $("case-detail").innerHTML = `
      <div class="case-head"><b>${esc(c.id)}</b> <span class="dim">${when(c.created_at)} · by ${esc(c.created_by)} · due ${when(c.due_at)}</span></div>
      ${c.image ? `<div class="case-pic"><img class="case-img" alt="Uploaded image" src="/api/cases/${encodeURIComponent(c.id)}/image" /></div>
        ${window.FS.editMap(r) ? `<button class="btn btn-sm" data-act="heat">HEATMAP</button> <span class="dim small">What drove the photo model's verdict. Not proof of an edit.</span>` : ""}` : `<p class="dim">Image deleted (retention period over).</p>`}
      <div class="verdict ${card.cls}">${card.html}</div>
      ${c.links.map((x) => `<div class="case-link"><button class="btn btn-sm" data-case="${esc(x.case)}">${esc(x.case)}</button>
        ${esc(window.FS.linkLabel[x.kind] || x.kind)}${x.other_person ? ' <b class="late">OTHER IDENTITY</b>' : ""}</div>`).join("")}
      ${c.decision ? `<p>Decision: <b>${esc(c.decision)}</b> (${esc(c.label)}) by ${esc(c.decided_by)}${c.second_by ? `, confirmed by ${esc(c.second_by)}` : ""}</p>` : ""}
      <div class="case-notes">${c.notes.map((n) => `<div><span class="dim">${when(n.at)} ${esc(n.author)}</span> ${esc(n.text)}</div>`).join("")}</div>
      ${can("admin", "analyst") ? `<textarea id="case-text" rows="2" maxlength="2000" placeholder="${deciding || second ? "Reason (required)" : "Note"}"></textarea>` : ""}
      <div class="case-acts">
        ${acts.join("")}
        ${can("admin", "analyst") ? `<button class="btn" data-act="note">ADD NOTE</button>` : ""}
        ${deciding ? `<select id="case-label"><option value="unknown">label: unknown</option><option value="genuine">label: genuine</option><option value="fraud">label: fraud</option></select>
          <button class="btn" data-act="approve">APPROVE</button><button class="btn" data-act="reject">REJECT</button>` : ""}
        ${second ? `<button class="btn" data-act="confirm">CONFIRM REJECTION</button><button class="btn" data-act="return">RETURN TO QUEUE</button>` : ""}
        ${can("admin") ? `<button class="btn" data-act="delete">DELETE CASE</button>` : ""}
      </div>`;
    document.querySelectorAll("#case-detail .meter-fill").forEach((f) => (f.style.width = `${f.dataset.w}%`));
    document.querySelectorAll("#case-rows tr").forEach((t) => t.classList.toggle("active", t.dataset.id === id));
  }

  async function act(name) {
    if (name === "heat") {
      const pic = document.querySelector(".case-pic"), old = pic.querySelector(".heat");
      return old ? old.remove() : pic.appendChild(window.FS.heatCanvas(window.FS.editMap(openReport)));
    }
    const id = openId, base = `/api/cases/${id}`, text = $("case-text")?.value || "";
    if (name === "claim" || name === "release") await api(`${base}/${name}`, "POST");
    else if (name === "note") await api(`${base}/notes`, "POST", { text });
    else if (name === "approve" || name === "reject") await api(`${base}/decision`, "POST", { decision: name, label: $("case-label").value, reason: text });
    else if (name === "confirm" || name === "return") await api(`${base}/second`, "POST", { confirm: name === "confirm", reason: text });
    else if (name === "delete") {
      if (!confirm(`Delete ${id} and its image permanently?`)) return;
      await api(base, "DELETE");
      openId = null;
      $("case-detail").innerHTML = "";
      return loadCases();
    }
    await openCase(id);
    await loadCases();
  }

  // ── dashboard ───────────────────────────────────────────────
  async function loadDashboard() {
    window.FS.drawDashboard(await api(`/api/dashboard?days=${$("dash-days").value}`), $("dash-root"));
  }

  // ── rings ───────────────────────────────────────────────────
  async function loadRings() {
    const data = await api(`/api/rings?rings_only=${!$("rings-all").checked}`);
    window.FS.drawRings(data, $("ring-root"), (id) => { show("cases"); run(() => openCase(id)); });
  }

  // ── audit ───────────────────────────────────────────────────
  const share = (v) => (v.rate === null ? "—" : `${v.hits}/${v.n} = ${Math.round(v.rate * 100)}% (${Math.round(v.low * 100)}–${Math.round(v.high * 100)}%)`);
  async function loadEvaluation() {
    const e = await api("/api/evaluation");
    const rows = [["Fraud not approved", "fraud_not_approved"], ["Fraud rejected", "fraud_rejected"], ["Genuine not approved", "genuine_not_approved"], ["Genuine rejected", "genuine_rejected"]];
    $("eval-body").innerHTML = `<table><thead><tr><th>SHARE (95% INTERVAL)</th><th>PASSPORT</th><th>IMAGE</th></tr></thead><tbody>
      ${rows.map(([name, key]) => `<tr><td>${name}</td><td>${share(e.passport[key])}</td><td>${share(e.image[key])}</td></tr>`).join("")}</tbody></table>
      ${["passport", "image"].flatMap((m) => e[m].warnings.map((w) => `<p class="adv-review">${m.toUpperCase()}: ${esc(w)}</p>`)).join("")}
      <p class="dim">${esc(e.note)}</p>`;
  }

  async function loadAudit() {
    await loadEvaluation();
    const data = await api("/api/audit?limit=200");
    const i = data.integrity;
    $("audit-state").textContent = i.intact ? `INTACT · ${i.entries} entries verified` : `BROKEN at entry ${i.broken_at}`;
    $("audit-state").className = i.intact ? "adv-approve" : "adv-reject";
    $("audit-rows").innerHTML = data.entries.map((e) => `
      <tr><td>${e.id}</td><td>${when(e.at)}</td><td>${esc(e.actor)}</td><td>${esc(e.action)}</td><td>${esc(e.target)}</td>
      <td>${esc(Object.entries(e.detail).map(([k, v]) => `${k}=${v}`).join(" "))}</td><td>${esc(e.ip)}</td></tr>`).join("");
  }

  // ── users ───────────────────────────────────────────────────
  const ROLES = ["analyst", "auditor", "submitter", "admin"];
  async function loadUsers() {
    const users = await api("/api/users");
    $("user-rows").innerHTML = users.map((u) => `
      <tr data-id="${u.id}"><td>${esc(u.username)}</td>
      <td><select data-field="role">${ROLES.map((r) => `<option ${r === u.role ? "selected" : ""}>${r}</option>`).join("")}</select></td>
      <td><button class="btn btn-sm" data-field="active" data-value="${!u.active}">${u.active ? "DISABLE" : "ENABLE"}</button></td></tr>`).join("");
  }
  const change = (id, body) => run(async () => { try { await api(`/api/users/${id}`, "PATCH", body); } finally { await loadUsers(); } });

  // ── wiring ──────────────────────────────────────────────────
  window.FS.ready.then(() => {
    const allowed = { scan: ["admin", "analyst", "submitter"], dashboard: ["admin", "analyst", "auditor"], cases: ["admin", "analyst", "auditor"], rings: ["admin", "analyst", "auditor"], audit: ["admin", "auditor"], users: ["admin"] };
    document.querySelectorAll(".ops-tab").forEach((b) => {
      b.classList.toggle("hidden", !can(...allowed[b.dataset.view]));
      b.addEventListener("click", () => show(b.dataset.view));
    });
    show(can(...allowed.scan) ? "scan" : "cases");

    $("case-filter").addEventListener("change", () => { offset = 0; run(loadCases); });
    $("dash-days").addEventListener("change", () => run(loadDashboard));
    $("rings-all").addEventListener("change", () => run(loadRings));
    $("case-prev").addEventListener("click", () => { offset = Math.max(0, offset - PAGE); run(loadCases); });
    $("case-next").addEventListener("click", () => { offset += PAGE; run(loadCases); });
    const pick = (e) => { const id = e.target.closest("tr")?.dataset.id; if (id) run(() => openCase(id)); };
    $("case-rows").addEventListener("click", pick);
    $("case-rows").addEventListener("keydown", (e) => { if (e.key === "Enter") pick(e); });
    $("case-detail").addEventListener("click", (e) => {
      const link = e.target.closest("[data-case]")?.dataset.case;
      const name = e.target.closest("[data-act]")?.dataset.act;
      if (link) run(() => openCase(link));
      else if (name) run(() => act(name));
    });
    $("user-rows").addEventListener("change", (e) => { if (e.target.dataset.field === "role") change(e.target.closest("tr").dataset.id, { role: e.target.value }); });
    $("user-rows").addEventListener("click", (e) => { if (e.target.dataset.field === "active") change(e.target.closest("tr").dataset.id, { active: e.target.dataset.value === "true" }); });
    $("user-form").addEventListener("submit", (e) => {
      e.preventDefault();
      run(async () => {
        await api("/api/users", "POST", { username: $("new-user").value, password: $("new-pass").value, role: $("new-role").value });
        e.target.reset();
        await loadUsers();
      });
    });
  });
})();
