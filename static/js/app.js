/**
 * app.js — LoanSense Client-Side Logic
 * Handles view routing, form submission, gauge animation, SHAP chart, history table.
 */

// ── State ─────────────────────────────────────────────────────────────────────
let currentMode = null;   // 'preloan' | 'postloan'
const CIRC = 2 * Math.PI * 80;  // SVG circle circumference (r=80)

// ── View Router ───────────────────────────────────────────────────────────────
function showView(name) {
    document.querySelectorAll('.view').forEach(v => v.classList.remove('active'));
    const map = {
        landing: 'viewLanding',
        preloan: 'viewPreloan',
        postloan: 'viewPostloan',
        result: 'viewResult',
        history: 'viewHistory',
    };
    const el = document.getElementById(map[name]);
    if (el) el.classList.add('active');

    // Nav button state
    document.getElementById('navHome').classList.toggle('active', name === 'landing');
    document.getElementById('navHistory').classList.toggle('active', name === 'history');

    window.scrollTo({ top: 0, behavior: 'smooth' });
}

function goBackFromResult() {
    showView(currentMode || 'landing');
}

// ── Form Submission ───────────────────────────────────────────────────────────
async function submitForm(event, mode) {
    event.preventDefault();
    currentMode = mode;

    const form = event.target;
    const btn = document.getElementById(`btn${mode.charAt(0).toUpperCase() + mode.slice(1)}`);
    const data = {};

    // Collect form values
    new FormData(form).forEach((val, key) => {
        data[key] = isNaN(val) || val === '' ? val : +val;
    });

    // Loading state
    setLoading(btn, true);

    try {
        const res = await fetch(`/api/predict/${mode}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(data),
        });
        const json = await res.json();

        if (!res.ok) {
            showToast(json.error || 'Prediction failed', 'error');
            return;
        }

        renderResult(json, mode);
        showView('result');
    } catch (err) {
        showToast('Network error — is the server running?', 'error');
        console.error(err);
    } finally {
        setLoading(btn, false);
    }
}

function setLoading(btn, loading) {
    btn.disabled = loading;
    btn.querySelector('.btn-text').style.display = loading ? 'none' : '';
    btn.querySelector('.btn-spinner').classList.toggle('hidden', !loading);
}

// ── Result Rendering ──────────────────────────────────────────────────────────
function renderResult(data, mode) {
    const { probability, risk_category, shap_values } = data;
    const pct = Math.round(probability * 100);
    const riskKey = risk_category.toLowerCase().split(' ')[0]; // 'low'|'medium'|'high'

    // Mode badge
    const badge = document.getElementById('resultModeBadge');
    badge.textContent = mode === 'preloan' ? 'Pre-Loan Eligibility' : 'Post-Loan Monitoring';
    badge.className = `result-mode-badge form-badge ${mode === 'preloan' ? 'pre' : 'post'}`;

    // Gauge value text
    document.getElementById('gaugeValue').textContent = `${pct}%`;

    // Gauge color
    const fillEl = document.getElementById('gaugeFill');
    const colorMap = { low: '#22C55E', medium: '#F59E0B', high: '#EF4444' };
    fillEl.style.stroke = colorMap[riskKey] || '#3B82F6';

    // Animate gauge (small delay so view transition finishes)
    fillEl.style.strokeDashoffset = CIRC;
    setTimeout(() => {
        const offset = CIRC - (probability * CIRC);
        fillEl.style.strokeDashoffset = offset;
    }, 120);

    // Risk badge
    const riskEl = document.getElementById('riskBadge');
    riskEl.textContent = risk_category;
    riskEl.className = `risk-badge ${riskKey}`;

    // SHAP chart
    renderShap(shap_values || []);
}

// ── SHAP Chart ────────────────────────────────────────────────────────────────
function renderShap(shapValues) {
    const container = document.getElementById('shapChart');
    if (!shapValues || shapValues.length === 0) {
        container.innerHTML = '<div class="shap-empty">SHAP unavailable for this prediction</div>';
        return;
    }

    const maxAbs = Math.max(...shapValues.map(s => Math.abs(s.value)));

    container.innerHTML = shapValues.map(item => {
        const pct = maxAbs > 0 ? (Math.abs(item.value) / maxAbs * 100).toFixed(1) : 0;
        const pos = item.value >= 0;
        const name = formatFeatureName(item.feature);
        const val = item.value.toFixed(4);

        return `
      <div class="shap-bar-row">
        <div class="shap-feature-name" title="${item.feature}">${name}</div>
        <div class="shap-bar-track">
          <div class="shap-bar-fill ${pos ? 'positive' : 'negative'}" style="width:0%" data-target="${pct}%"></div>
        </div>
        <div class="shap-value-text" style="color:${pos ? '#FCA5A5' : '#86EFAC'}">${val}</div>
      </div>
    `;
    }).join('');

    // Animate bars after a frame
    requestAnimationFrame(() => {
        requestAnimationFrame(() => {
            container.querySelectorAll('.shap-bar-fill').forEach(bar => {
                bar.style.width = bar.dataset.target;
            });
        });
    });
}

function formatFeatureName(raw) {
    // Convert "feature_42", "int_rate", "Feature 5" → readable label
    return raw
        .replace(/^feature[_ ](\d+)$/i, 'Feature $1')
        .replace(/_/g, ' ')
        .replace(/\b\w/g, c => c.toUpperCase())
        .slice(0, 22);
}

// ── History ───────────────────────────────────────────────────────────────────
async function loadHistory() {
    showView('history');
    document.getElementById('navHistory').classList.add('active');
    const tbody = document.getElementById('historyBody');
    tbody.innerHTML = '<tr><td colspan="5" class="history-empty">Loading...</td></tr>';

    try {
        const res = await fetch('/api/history');
        const data = await res.json();

        if (!data.length) {
            tbody.innerHTML = '<tr><td colspan="5" class="history-empty">No predictions yet. Make your first prediction!</td></tr>';
            return;
        }

        tbody.innerHTML = data.map((row, i) => {
            const riskKey = row.risk_category.toLowerCase().split(' ')[0];
            const modeLabel = row.mode === 'preloan' ? 'Pre-Loan' : 'Post-Loan';
            return `
        <tr>
          <td style="color:var(--text-muted)">${i + 1}</td>
          <td><span class="hist-mode ${row.mode}">${modeLabel}</span></td>
          <td><span class="hist-prob">${(row.probability * 100).toFixed(1)}%</span></td>
          <td><span class="hist-risk ${riskKey}">${row.risk_category}</span></td>
          <td class="hist-date">${row.created_at}</td>
        </tr>
      `;
        }).join('');

    } catch (err) {
        tbody.innerHTML = '<tr><td colspan="5" class="history-empty">Failed to load history.</td></tr>';
    }
}

// ── Toast ─────────────────────────────────────────────────────────────────────
let toastTimer = null;
function showToast(msg, type = 'info') {
    const el = document.getElementById('toast');
    el.textContent = msg;
    el.className = `toast ${type} show`;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { el.classList.remove('show'); }, 4000);
}

// ── Init ──────────────────────────────────────────────────────────────────────
showView('landing');
