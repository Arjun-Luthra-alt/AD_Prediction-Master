/* Zero-dependency SVG Chart & Visualization Library for NeuroScan AI */

const NeuroCharts = {
  escapeHtml(text) {
    return String(text)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  },

  renderHorizontalBars(containerId, items, options = {}) {
    const el = document.getElementById(containerId);
    if (!el || !items || !items.length) return;
    const maxVal = options.maxVal || Math.max(...items.map((d) => d.value), 1e-6);
    const suffix = options.suffix ?? "";
    const decimals = options.decimals ?? 1;
    const defaultColor = options.color || "#0ea5e9";

    const rowHeight = 36;
    const labelW = options.labelWidth || 155;
    const valW = 58;
    const width = 560;
    const height = items.length * rowHeight + 12;
    const barMaxW = width - labelW - valW - 14;

    let rows = "";
    items.forEach((item, idx) => {
      const y = idx * rowHeight + 8;
      const pct = Math.max(0, Math.min(1, item.value / maxVal));
      const barW = Math.max(3, pct * barMaxW);
      const color = item.color || defaultColor;
      const formatted = (item.displayValue !== undefined)
        ? item.displayValue
        : `${item.value.toFixed(decimals)}${suffix}`;
      rows += `
        <text x="0" y="${y + 16}" font-size="12" font-weight="600" fill="#334155">${this.escapeHtml(item.label)}</text>
        <rect x="${labelW}" y="${y + 4}" width="${barMaxW}" height="16" rx="8" fill="#f1f5f9" />
        <rect x="${labelW}" y="${y + 4}" width="${barW.toFixed(1)}" height="16" rx="8" fill="${color}" />
        <text x="${labelW + barMaxW + 10}" y="${y + 16}" font-size="12" font-weight="700" fill="#0f172a">${this.escapeHtml(formatted)}</text>
      `;
    });

    el.innerHTML = `<svg viewBox="0 0 ${width} ${height}" width="100%" height="auto">${rows}</svg>`;
  },

  renderVerticalBarComparison(containerId, labels, series, options = {}) {
    const el = document.getElementById(containerId);
    if (!el || !labels.length || !series.length) return;

    const width = 620;
    const height = 260;
    const padL = 44, padR = 16, padT = 32, padB = 48;
    const plotW = width - padL - padR;
    const plotH = height - padT - padB;
    const maxY = options.maxY || 100;

    let grid = "";
    for (let i = 0; i <= 4; i++) {
      const val = (maxY * i) / 4;
      const y = padT + plotH - (plotH * i) / 4;
      grid += `
        <line x1="${padL}" y1="${y}" x2="${width - padR}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="3 3" />
        <text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="#64748b">${val.toFixed(0)}${options.suffix || ""}</text>
      `;
    }

    const groupW = plotW / labels.length;
    const barW = Math.min(34, (groupW * 0.72) / series.length);
    let bars = "";
    labels.forEach((lbl, gIdx) => {
      const groupCenter = padL + groupW * (gIdx + 0.5);
      const totalBarsW = series.length * barW + (series.length - 1) * 6;
      const startX = groupCenter - totalBarsW / 2;

      series.forEach((s, sIdx) => {
        const val = s.data[gIdx] || 0;
        const h = Math.max(2, (val / maxY) * plotH);
        const x = startX + sIdx * (barW + 6);
        const y = padT + plotH - h;
        bars += `
          <rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${h.toFixed(1)}" rx="5" fill="${s.color}">
            <title>${this.escapeHtml(lbl)} - ${this.escapeHtml(s.name)}: ${val.toFixed(2)}${options.suffix || ""}</title>
          </rect>
          <text x="${(x + barW / 2).toFixed(1)}" y="${(y - 5).toFixed(1)}" text-anchor="middle" font-size="10" font-weight="700" fill="#0f172a">${val.toFixed(1)}</text>
        `;
      });

      bars += `<text x="${groupCenter.toFixed(1)}" y="${height - 16}" text-anchor="middle" font-size="11" font-weight="600" fill="#334155">${this.escapeHtml(lbl)}</text>`;
    });

    let legend = "";
    series.forEach((s, idx) => {
      const lx = padL + idx * 145;
      legend += `
        <rect x="${lx}" y="6" width="12" height="12" rx="3" fill="${s.color}" />
        <text x="${lx + 18}" y="16" font-size="11" font-weight="600" fill="#334155">${this.escapeHtml(s.name)}</text>
      `;
    });

    el.innerHTML = `<svg viewBox="0 0 ${width} ${height}" width="100%" height="auto">${legend}${grid}${bars}</svg>`;
  },

  renderDualLineChart(containerId, points) {
    const el = document.getElementById(containerId);
    if (!el || !points || !points.length) return;

    const width = 640, height = 260;
    const padL = 46, padR = 46, padT = 30, padB = 38;
    const plotW = width - padL - padR;
    const plotH = height - padT - padB;
    const n = points.length;
    const maxLoss = Math.max(...points.map((p) => p.train_loss), 1.0);

    const xAt = (i) => padL + (i / Math.max(n - 1, 1)) * plotW;
    const yAcc = (v) => padT + plotH - v * plotH;
    const yLoss = (v) => padT + plotH - (v / maxLoss) * plotH;

    let accPath = "";
    let lossPath = "";
    points.forEach((p, i) => {
      const cmd = i === 0 ? "M" : "L";
      accPath += `${cmd}${xAt(i).toFixed(1)},${yAcc(p.val_acc).toFixed(1)} `;
      lossPath += `${cmd}${xAt(i).toFixed(1)},${yLoss(p.train_loss).toFixed(1)} `;
    });

    let grid = "";
    for (let i = 0; i <= 4; i++) {
      const y = padT + plotH - (plotH * i) / 4;
      grid += `
        <line x1="${padL}" y1="${y}" x2="${width - padR}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="3 3" />
        <text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="#0284c7">${(i * 25)}%</text>
        <text x="${width - padR + 8}" y="${y + 4}" font-size="11" fill="#f59e0b">${((maxLoss * i) / 4).toFixed(2)}</text>
      `;
    }

    const ticks = [1, Math.ceil(n / 2), n];
    ticks.forEach((ep) => {
      const x = xAt(ep - 1);
      grid += `<text x="${x.toFixed(1)}" y="${height - 12}" text-anchor="middle" font-size="11" fill="#64748b">Ep ${ep}</text>`;
    });

    const legend = `
      <rect x="${padL}" y="6" width="12" height="4" rx="2" fill="#0ea5e9" />
      <text x="${padL + 18}" y="12" font-size="11" font-weight="600" fill="#334155">Val Accuracy (%)</text>
      <rect x="${padL + 145}" y="6" width="12" height="4" rx="2" fill="#f59e0b" />
      <text x="${padL + 163}" y="12" font-size="11" font-weight="600" fill="#334155">Train Loss</text>
    `;

    el.innerHTML = `
      <svg viewBox="0 0 ${width} ${height}" width="100%" height="auto">
        ${legend}${grid}
        <path d="${lossPath}" fill="none" stroke="#f59e0b" stroke-width="2.5" stroke-linejoin="round" />
        <path d="${accPath}" fill="none" stroke="#0ea5e9" stroke-width="2.8" stroke-linejoin="round" />
      </svg>
    `;
  },

  renderDonutChart(containerId, segments, centerLabel = "") {
    const el = document.getElementById(containerId);
    if (!el || !segments || !segments.length) return;
    const total = segments.reduce((s, d) => s + d.value, 0) || 1;
    const cx = 110, cy = 110, r = 74, circ = 2 * Math.PI * r;

    let offset = 0;
    let arcs = "";
    let legend = "";
    segments.forEach((seg, idx) => {
      const dash = (seg.value / total) * circ;
      arcs += `
        <circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="${seg.color}" stroke-width="24"
          stroke-dasharray="${dash.toFixed(2)} ${circ.toFixed(2)}"
          stroke-dashoffset="${(-offset).toFixed(2)}"
          transform="rotate(-90 ${cx} ${cy})">
          <title>${this.escapeHtml(seg.label)}: ${seg.value}</title>
        </circle>
      `;
      offset += dash;
      const ly = 32 + idx * 36;
      const pct = ((seg.value / total) * 100).toFixed(1);
      legend += `
        <rect x="235" y="${ly}" width="12" height="12" rx="3" fill="${seg.color}" />
        <text x="254" y="${ly + 10}" font-size="12" font-weight="600" fill="#334155">${this.escapeHtml(seg.label)}</text>
        <text x="254" y="${ly + 24}" font-size="11" fill="#64748b">${seg.value} (${pct}%)</text>
      `;
    });

    el.innerHTML = `
      <svg viewBox="0 0 440 220" width="100%" height="auto">
        ${arcs}
        <text x="${cx}" y="${cy - 2}" text-anchor="middle" font-size="19" font-weight="700" fill="#0f172a">${total}</text>
        <text x="${cx}" y="${cy + 16}" text-anchor="middle" font-size="11" fill="#64748b">${this.escapeHtml(centerLabel)}</text>
        ${legend}
      </svg>
    `;
  },

  renderGauge(containerId, prob0to1, labelText) {
    const el = document.getElementById(containerId);
    if (!el) return;
    const p = Math.max(0, Math.min(1, prob0to1));
    const pct = (p * 100).toFixed(1);
    const r = 82, cx = 120, cy = 112;
    const halfCirc = Math.PI * r;
    const fillLen = p * halfCirc;
    const color = p >= 0.65 ? "#ef4444" : p >= 0.35 ? "#f59e0b" : "#10b981";

    el.innerHTML = `
      <svg viewBox="0 0 240 142" width="100%" style="max-width:260px;display:block;margin:0 auto;">
        <path d="M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}" fill="none" stroke="#e2e8f0" stroke-width="18" stroke-linecap="round" />
        <path d="M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}" fill="none" stroke="${color}" stroke-width="18" stroke-linecap="round"
          stroke-dasharray="${fillLen.toFixed(1)} ${halfCirc.toFixed(1)}" />
        <text x="${cx}" y="${cy - 18}" text-anchor="middle" font-size="26" font-weight="700" fill="#0f172a">${pct}%</text>
        <text x="${cx}" y="${cy + 4}" text-anchor="middle" font-size="12" font-weight="600" fill="${color}">${this.escapeHtml(labelText)}</text>
      </svg>
    `;
  },

  renderConfusionMatrix(containerId, labels, matrix) {
    const el = document.getElementById(containerId);
    if (!el || !matrix || !matrix.length) return;
    let html = `<table class="cm-table"><thead><tr><th>True \\ Pred</th>`;
    labels.forEach((l) => {
      html += `<th>${this.escapeHtml(l.replace(/_/g, " "))}</th>`;
    });
    html += `</tr></thead><tbody>`;

    matrix.forEach((row, rIdx) => {
      const rowSum = row.reduce((a, b) => a + b, 0) || 1;
      html += `<tr><th>${this.escapeHtml(labels[rIdx].replace(/_/g, " "))}</th>`;
      row.forEach((val, cIdx) => {
        const ratio = val / rowSum;
        const bg = rIdx === cIdx
          ? `rgba(14, 165, 233, ${(0.18 + ratio * 0.72).toFixed(2)})`
          : `rgba(239, 68, 68, ${(val > 0 ? 0.08 + ratio * 0.55 : 0.03).toFixed(2)})`;
        const fg = (rIdx === cIdx && ratio > 0.55) ? "#ffffff" : "#0f172a";
        html += `<td class="cm-cell" style="background:${bg};color:${fg}">${val}<div style="font-size:0.68rem;font-weight:500">${(ratio * 100).toFixed(0)}%</div></td>`;
      });
      html += `</tr>`;
    });
    html += `</tbody></table>`;
    el.innerHTML = html;
  }
};
