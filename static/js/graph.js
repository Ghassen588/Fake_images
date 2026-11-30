/* Fraud-ring view: one small node-link drawing per group of linked cases. */
(() => {
  "use strict";
  const NS = "http://www.w3.org/2000/svg";
  const W = 460, H = 320, PAD = 34;
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const KIND = { same_file: "same file", near_image: "near-identical image", same_number: "same passport number", same_face: "similar face" };

  // Deterministic spring layout, scaled to fit the frame
  function layout(g) {
    const n = g.cases.length;
    const pos = g.cases.map((_, i) => ({ x: Math.cos((2 * Math.PI * i) / n), y: Math.sin((2 * Math.PI * i) / n) }));
    const index = new Map(g.cases.map((c, i) => [c.id, i]));
    const k = 1.2 / Math.sqrt(n);
    for (let step = 0; step < 200; step++) {
      const move = pos.map(() => ({ x: 0, y: 0 }));
      for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
        const dx = pos[i].x - pos[j].x, dy = pos[i].y - pos[j].y, d = Math.hypot(dx, dy) || 0.01, f = (k * k) / d / d;
        move[i].x += dx * f; move[i].y += dy * f; move[j].x -= dx * f; move[j].y -= dy * f;
      }
      for (const e of g.edges) {
        const a = index.get(e.a), b = index.get(e.b), dx = pos[a].x - pos[b].x, dy = pos[a].y - pos[b].y, f = Math.hypot(dx, dy) / k;
        move[a].x -= dx * f; move[a].y -= dy * f; move[b].x += dx * f; move[b].y += dy * f;
      }
      const limit = 0.12 * (1 - step / 200);
      pos.forEach((p, i) => { const l = Math.hypot(move[i].x, move[i].y) || 1, s = Math.min(l, limit) / l; p.x += move[i].x * s; p.y += move[i].y * s; });
    }
    const xs = pos.map((p) => p.x), ys = pos.map((p) => p.y);
    const fit = (v, all, size) => { const lo = Math.min(...all), span = Math.max(...all) - lo; return span < 1e-6 ? size / 2 : PAD + ((v - lo) / span) * (size - 2 * PAD); };
    return new Map(g.cases.map((c, i) => [c.id, { x: fit(pos[i].x, xs, W), y: fit(pos[i].y, ys, H) }]));
  }

  function node(tag, attrs, text) {
    const el = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
    if (text) el.appendChild(document.createElementNS(NS, "title")).textContent = text;
    return el;
  }

  function draw(g, onOpen) {
    const at = layout(g);
    const svg = node("svg", { viewBox: `0 0 ${W} ${H}`, class: "ring-svg", role: "group", "aria-label": `${g.cases.length} linked cases` });
    for (const e of g.edges) {
      const a = at.get(e.a), b = at.get(e.b);
      const title = `${e.kinds.map((k) => KIND[k] || k).join(", ")}${e.other_person ? " · different identities" : ""}`;
      svg.appendChild(node("line", { x1: a.x, y1: a.y, x2: b.x, y2: b.y, class: e.other_person ? "edge conflict" : "edge" }));
      svg.appendChild(node("line", { x1: a.x, y1: a.y, x2: b.x, y2: b.y, class: "edge-hit" }, title));
    }
    for (const c of g.cases) {
      const p = at.get(c.id);
      const n = node("g", { class: `ring-node adv-${c.recommendation || "none"}`, tabindex: 0, role: "button", "aria-label": `Open ${c.id}`, transform: `translate(${p.x} ${p.y})` },
        `${c.id}\nrisk ${c.score ?? "—"} · ${c.recommendation || "—"} · ${c.status}${c.label ? ` · ${c.label}` : ""}`);
      n.appendChild(node("circle", { r: 13 }));
      const t = node("text", { "text-anchor": "middle", y: 4 });
      t.textContent = c.label === "fraud" ? "✖" : c.score == null ? "?" : Math.round(c.score);
      n.appendChild(t);
      const open = () => onOpen(c.id);
      n.addEventListener("click", open);
      n.addEventListener("keydown", (ev) => { if (ev.key === "Enter") open(); });
      svg.appendChild(n);
    }
    return svg;
  }

  window.FS.drawRings = (data, root, onOpen) => {
    root.innerHTML = data.groups.length ? "" : `<p class="dim">No linked cases.</p>`;
    data.groups.forEach((g, i) => {
      const card = document.createElement("figure");
      card.className = "ring-card";
      card.innerHTML = `<figcaption><b>${g.ring ? "RING" : "GROUP"} ${i + 1}</b> · ${g.cases.length} cases · highest risk ${esc(g.max_score)}${g.fraud ? ` · ${g.fraud} confirmed fraud` : ""}</figcaption>`;
      card.appendChild(draw(g, onOpen));
      const list = document.createElement("details");
      list.innerHTML = `<summary>Links as a table</summary><table><tbody>${g.edges.map((e) => `<tr><td>${esc(e.a)}</td><td>${esc(e.b)}</td><td>${e.kinds.map((k) => esc(KIND[k] || k)).join(", ")}</td><td>${e.other_person ? "different identities" : ""}</td></tr>`).join("")}</tbody></table>`;
      card.appendChild(list);
      root.appendChild(card);
    });
    if (data.hidden) root.insertAdjacentHTML("beforeend", `<p class="dim">${data.hidden} more groups not drawn.</p>`);
  };
})();
