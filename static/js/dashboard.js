/* Operations dashboard: tiles, daily volume (stacked columns), top reasons (bars). */
(() => {
  "use strict";
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const SERIES = [["approve", "Approve"], ["review", "Review"], ["reject", "Reject"]];

  const share = (v) => (v.n ? `${Math.round((v.hits / v.n) * 100)}%` : "—");
  const tile = (name, value, note) => `<div class="dash-tile"><span>${name}</span><b>${value}</b><small>${note}</small></div>`;

  // Axis maximum: 1, 2 or 5 × 10ⁿ, so ticks are round whole numbers
  function niceMax(v) {
    if (v <= 4) return 4;
    const p = 10 ** Math.floor(Math.log10(v));
    return [1, 2, 4, 6, 8, 10].map((m) => m * p).find((m) => m >= v);
  }

  function daily(days) {
    const W = 900, H = 240, L = 36, R = 8, T = 10, B = 26, plot = H - T - B;
    const max = niceMax(Math.max(...days.map((d) => d.approve + d.review + d.reject)));
    const step = (W - L - R) / days.length, width = Math.min(24, step * 0.7);
    const y = (v) => T + plot - (v / max) * plot;
    const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => f * max).filter(Number.isInteger);
    const every = Math.ceil(days.length / 10);
    const bars = days.map((d, i) => {
      const x = L + step * i + (step - width) / 2;
      let base = 0;
      const parts = SERIES.map(([key]) => {
        if (!d[key]) return "";
        const top = y(base + d[key]), h = Math.max(1, y(base) - top - 2);       // 2 px gap between segments
        base += d[key];
        return `<rect class="s-${key}" x="${x}" y="${top}" width="${width}" height="${h}" rx="2" />`;
      }).join("");
      const tip = `${d.day}: ${SERIES.map(([k, n]) => `${n} ${d[k]}`).join(", ")}`;
      return `<g class="day" tabindex="0" role="img" aria-label="${tip}" data-tip="${tip}">${parts}<rect class="hit" x="${L + step * i}" y="${T}" width="${step}" height="${plot}" /></g>
        ${i % every === 0 ? `<text class="axis" x="${x + width / 2}" y="${H - 8}" text-anchor="middle">${d.day.slice(5)}</text>` : ""}`;
    }).join("");
    return `<svg viewBox="0 0 ${W} ${H}" class="dash-svg">
      ${ticks.map((t) => `<line class="gridline" x1="${L}" x2="${W - R}" y1="${y(t)}" y2="${y(t)}" /><text class="axis" x="${L - 6}" y="${y(t) + 3}" text-anchor="end">${t}</text>`).join("")}
      ${bars}</svg>`;
  }

  function reasons(list) {
    const max = Math.max(...list.map((r) => r.count));
    return list.map((r) => `<div class="reason" title="${esc(r.label)}: ${r.count}"><span>${esc(r.label)}</span><i><u style="width:${(r.count / max) * 100}%"></u></i><b>${r.count}</b></div>`).join("");
  }

  window.FS.drawDashboard = (d, root) => {
    root.innerHTML = `
      <div class="dash-tiles">
        ${tile("SCANS", d.scans, `last ${d.days} days`)}
        ${tile("WAITING", d.waiting, "cases not closed, any date")}
        ${tile("LATE", d.late, "past their deadline")}
        ${tile("TIME TO CLOSE", d.median_hours === null ? "—" : `${d.median_hours} h`, "median")}
        ${tile("FRAUD", share(d.fraud), `${d.fraud.hits} of ${d.fraud.n} labelled cases`)}
        ${tile("DISAGREEMENT", share(d.disagreement), `analyst overruled the score in ${d.disagreement.hits} of ${d.disagreement.n}`)}
      </div>
      <h3>SCANS PER DAY (UTC), BY RECOMMENDATION</h3>
      <div class="dash-legend">${SERIES.map(([k, n]) => `<span><i class="s-${k}"></i>${n}</span>`).join("")}<span id="dash-tip" class="dash-tip" aria-live="polite"></span></div>
      ${d.scans ? daily(d.daily) : `<p class="dim">No scans in this period.</p>`}
      ${d.scans ? `<details><summary>Show as a table</summary><div class="ops-scroll"><table><thead><tr><th>DAY</th>${SERIES.map(([, n]) => `<th>${n.toUpperCase()}</th>`).join("")}</tr></thead>
        <tbody>${d.daily.filter((x) => x.approve + x.review + x.reject).map((x) => `<tr><td>${x.day}</td>${SERIES.map(([k]) => `<td>${x[k]}</td>`).join("")}</tr>`).join("")}</tbody></table></div></details>` : ""}
      <h3>MOST FREQUENT RISK REASONS</h3>
      ${d.reasons.length ? reasons(d.reasons) + `<p class="dim small">From the ${d.reasons_from} newest scans of the period.</p>` : `<p class="dim">None.</p>`}`;
    const tip = root.querySelector("#dash-tip");
    root.querySelectorAll(".day").forEach((g) => {
      const set = (t) => () => (tip.textContent = t);
      g.addEventListener("pointerenter", set(g.dataset.tip));
      g.addEventListener("focus", set(g.dataset.tip));
      g.addEventListener("pointerleave", set(""));
      g.addEventListener("blur", set(""));
    });
  };
})();
