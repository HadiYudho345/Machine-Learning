"""Komponen UI/UX Modern EV Dark Telemetry (SVG Baterai, Gauge Risiko Termal, & Kartu CRISP-DM).
Dirancang mengikuti standar WCAG 2.1 AA (kontras >= 4.5:1, SVG semantik, reduced-motion, tabular-nums)."""

from __future__ import annotations

import html


def _compact_html(raw: str) -> str:
    """Menghapus indentasi berlebih agar CommonMark Streamlit tidak merender HTML sebagai code block."""
    return "\n".join(line.strip() for line in raw.splitlines() if line.strip())

TIER_THEMES = {
    "Tier 1 - Optimal Cold/Home Charging": {
        "short": "TIER 1 • OPTIMAL",
        "label": "Aman / Pengisian Ideal",
        "accent": "#10B981",
        "surface": "rgba(16, 185, 129, 0.12)",
        "border": "rgba(16, 185, 129, 0.45)",
        "risk_score": 16,
        "icon_svg": '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#10B981" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/></svg>',
        "advice": (
            "Kondisi pengisian sangat ideal. Suhu lingkungan sejuk dan arus pengisian stabil "
            "meminimalkan laju degradasi elektrokimia sel baterai dalam jangka panjang."
        ),
    },
    "Tier 2 - Normal Fleet Operating": {
        "short": "TIER 2 • NORMAL",
        "label": "Operasional Harian Normal",
        "accent": "#38BDF8",
        "surface": "rgba(56, 189, 248, 0.12)",
        "border": "rgba(56, 189, 248, 0.45)",
        "risk_score": 42,
        "icon_svg": '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#38BDF8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/></svg>',
        "advice": (
            "Beban termal dan arus berada dalam batas toleransi operasional armada harian. "
            "Pertahankan sisa baterai awal di atas 15–20% sebelum sesi pengisian berikutnya."
        ),
    },
    "Tier 3 - Elevated Thermal Load": {
        "short": "TIER 3 • ELEVATED",
        "label": "Waspada Beban Termal Meningkat",
        "accent": "#F59E0B",
        "surface": "rgba(245, 158, 11, 0.13)",
        "border": "rgba(245, 158, 11, 0.50)",
        "risk_score": 70,
        "icon_svg": '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#F59E0B" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><path d="M12 9v4"/><path d="M12 17h.01"/></svg>',
        "advice": (
            "Terdeteksi peningkatan beban panas akibat suhu udara tinggi atau pemulihan dari "
            "baterai kritis (<12% SoC). Istirahatkan motor 10–15 menit di area teduh sebelum/sesudah cas."
        ),
    },
    "Tier 4 - Severe Fast-Charge/Overheat Stress": {
        "short": "TIER 4 • SEVERE",
        "label": "Kritis / Risiko Overheat Ekstrem",
        "accent": "#EF4444",
        "surface": "rgba(239, 68, 68, 0.15)",
        "border": "rgba(239, 68, 68, 0.55)",
        "risk_score": 93,
        "icon_svg": '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#EF4444" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>',
        "advice": (
            "PERINGATAN BMS: Kombinasi Fast-Charging pada suhu menyengat dan/atau Deep-Discharge "
            "mempercepat degradasi katoda baterai! Tunda fast-charging hingga suhu turun, batasi "
            "pengisian maksimal 80–85% SoC, atau gunakan slow/home charging."
        ),
    },
}


def get_global_css() -> str:
    """Token CSS terpusat untuk dashboard Modern EV Dark Mode."""
    return """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    :root {
        --bg-canvas: #0B1120;
        --bg-card: #151F33;
        --bg-card-alt: #1B2740;
        --border-subtle: rgba(148, 163, 184, 0.20);
        --text-primary: #F8FAFC;
        --text-secondary: #CBD5E1;
        --text-muted: #94A3B8;
        --accent-emerald: #10B981;
        --accent-cyan: #06B6D4;
    }

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1360px !important;
    }

    .ev-topbar {
        background: linear-gradient(135deg, rgba(21, 31, 51, 0.96) 0%, rgba(15, 23, 42, 0.98) 100%);
        border: 1px solid var(--border-subtle);
        border-radius: 14px;
        padding: 18px 22px;
        margin-bottom: 18px;
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 14px;
    }

    .ev-title-group h1 {
        font-size: 1.45rem !important;
        font-weight: 700 !important;
        color: var(--text-primary) !important;
        margin: 0 !important;
        line-height: 1.3 !important;
    }

    .ev-subtitle {
        color: var(--text-muted);
        font-size: 0.88rem;
        margin-top: 4px;
    }

    .ev-chip-row {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
    }

    .ev-chip {
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(16, 185, 129, 0.35);
        color: #6EE7B7;
        font-family: 'Fira Code', monospace;
        font-size: 0.76rem;
        font-weight: 600;
        padding: 5px 11px;
        border-radius: 999px;
        white-space: nowrap;
    }

    .ev-chip-cyan {
        background: rgba(6, 182, 212, 0.12);
        border: 1px solid rgba(6, 182, 212, 0.35);
        color: #67E8F9;
    }

    .ev-card {
        background: var(--bg-card);
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        padding: 18px;
        margin-bottom: 14px;
    }

    .ev-kpi-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
        gap: 12px;
        margin-top: 14px;
    }

    .ev-kpi-box {
        background: var(--bg-card-alt);
        border: 1px solid var(--border-subtle);
        border-radius: 10px;
        padding: 12px 14px;
    }

    .ev-kpi-label {
        color: var(--text-muted);
        font-size: 0.76rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }

    .ev-kpi-val {
        color: var(--text-primary);
        font-family: 'Fira Code', monospace;
        font-variant-numeric: tabular-nums;
        font-size: 1.22rem;
        font-weight: 700;
        margin-top: 4px;
    }

    .ev-kpi-sub {
        color: var(--text-secondary);
        font-size: 0.75rem;
        margin-top: 2px;
    }

    .prob-row {
        margin-bottom: 11px;
    }

    .prob-header {
        display: flex;
        justify-content: space-between;
        font-size: 0.84rem;
        color: var(--text-secondary);
        margin-bottom: 4px;
    }

    .prob-num {
        font-family: 'Fira Code', monospace;
        font-variant-numeric: tabular-nums;
        font-weight: 600;
        color: var(--text-primary);
    }

    .prob-track {
        width: 100%;
        height: 9px;
        background: #0F172A;
        border-radius: 999px;
        overflow: hidden;
        border: 1px solid rgba(148, 163, 184, 0.16);
    }

    .prob-fill {
        height: 100%;
        border-radius: 999px;
        transition: width 220ms ease-out;
    }

    .crisp-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
        gap: 12px;
        margin-bottom: 18px;
    }

    .crisp-card {
        background: var(--bg-card);
        border: 1px solid var(--border-subtle);
        border-top: 3px solid var(--accent-emerald);
        border-radius: 10px;
        padding: 14px 16px;
    }

    .crisp-step {
        font-family: 'Fira Code', monospace;
        font-size: 0.74rem;
        color: #6EE7B7;
        font-weight: 700;
        letter-spacing: 0.05em;
    }

    .crisp-title {
        font-size: 0.98rem;
        font-weight: 700;
        color: var(--text-primary);
        margin: 4px 0 6px 0;
    }

    .crisp-desc {
        font-size: 0.83rem;
        color: var(--text-secondary);
        line-height: 1.48;
        margin: 0;
    }

    button:focus-visible, [role="tab"]:focus-visible, input:focus-visible {
        outline: 2px solid #10B981 !important;
        outline-offset: 2px !important;
    }

    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
            transition: none !important;
            animation: none !important;
        }
    }
    </style>
    """


def render_topbar_html(model_name: str, brand: str, infra: str) -> str:
    b_safe = html.escape(brand)
    i_safe = html.escape(infra)
    m_safe = html.escape(model_name)
    return _compact_html(f"""
    <div class="ev-topbar">
        <div class="ev-title-group">
            <div style="display:flex;align-items:center;gap:10px;">
                <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#10B981" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                    <rect x="2" y="7" width="18" height="10" rx="2" ry="2"/>
                    <line x1="22" y1="11" x2="22" y2="13"/>
                    <polyline points="11 9 9 12 13 12 11 15"/>
                </svg>
                <h1>EV Battery Stress &amp; BMS Telemetry Console</h1>
            </div>
            <div class="ev-subtitle">Sistem Deteksi Risiko Termal Pengisian Motor Listrik Indonesia • Metodologi CRISP-DM</div>
        </div>
        <div class="ev-chip-row">
            <span class="ev-chip">MODEL: {m_safe.upper()} (F1 99.85%)</span>
            <span class="ev-chip ev-chip-cyan">{b_safe}</span>
            <span class="ev-chip ev-chip-cyan">{i_safe}</span>
        </div>
    </div>
    """)


def render_status_and_kpis_html(
    pred_class: str,
    confidence_pct: float,
    energy_kwh: float,
    speed_kw: float,
    c_rate: float,
    cost_idr: float,
) -> str:
    theme = TIER_THEMES[pred_class]
    return _compact_html(f"""
    <div class="ev-card" style="background:{theme['surface']}; border: 1.5px solid {theme['border']};">
        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px;flex-wrap:wrap;">
            <div style="display:flex;align-items:center;gap:10px;">
                {theme['icon_svg']}
                <div>
                    <div style="font-family:'Fira Code',monospace;font-size:0.78rem;font-weight:700;color:{theme['accent']};letter-spacing:0.05em;">
                        {theme['short']}
                    </div>
                    <div style="font-size:1.22rem;font-weight:700;color:#F8FAFC;margin-top:2px;">
                        {theme['label']}
                    </div>
                </div>
            </div>
            <div style="background:rgba(15,23,42,0.75);border:1px solid {theme['border']};border-radius:8px;padding:6px 12px;text-align:right;">
                <div style="font-size:0.7rem;color:#94A3B8;text-transform:uppercase;">Keyakinan Model</div>
                <div style="font-family:'Fira Code',monospace;font-size:1.05rem;font-weight:700;color:{theme['accent']};">
                    {confidence_pct:.1f}%
                </div>
            </div>
        </div>
        <p style="color:#E2E8F0;font-size:0.89rem;line-height:1.52;margin:12px 0 4px 0;">
            <strong style="color:#F8FAFC;">Rekomendasi BMS:</strong> {theme['advice']}
        </p>
    </div>
    <div class="ev-kpi-grid">
        <div class="ev-kpi-box">
            <div class="ev-kpi-label">Energi Pengisian</div>
            <div class="ev-kpi-val">{energy_kwh:.2f} <span style="font-size:0.82rem;color:#94A3B8;">kWh</span></div>
            <div class="ev-kpi-sub">Termasuk +10% loss AC-DC</div>
        </div>
        <div class="ev-kpi-box">
            <div class="ev-kpi-label">Daya Cas Efektif</div>
            <div class="ev-kpi-val">{speed_kw:.2f} <span style="font-size:0.82rem;color:#94A3B8;">kW</span></div>
            <div class="ev-kpi-sub">Laju transfer energi rata-rata</div>
        </div>
        <div class="ev-kpi-box">
            <div class="ev-kpi-label">Effective C-Rate</div>
            <div class="ev-kpi-val">{c_rate:.2f} <span style="font-size:0.82rem;color:#94A3B8;">C</span></div>
            <div class="ev-kpi-sub">Rasio arus terhadap kapasitas</div>
        </div>
        <div class="ev-kpi-box">
            <div class="ev-kpi-label">Estimasi Biaya</div>
            <div class="ev-kpi-val">Rp {int(cost_idr):,}</div>
            <div class="ev-kpi-sub">Tarif sesi infrastruktur</div>
        </div>
    </div>
    """)


def render_battery_and_thermal_svg_html(
    init_soc: float,
    final_soc: float,
    battery_cap: float,
    soh_pct: float,
    ambient_temp: float,
    thermal_idx: float,
    pred_class: str,
) -> str:
    """Visualisasi indikator baterai SVG (Initial -> Final SoC) & meteran risiko panas."""
    theme = TIER_THEMES[pred_class]
    delta_soc = max(final_soc - init_soc, 0.0)
    init_w = max(min(init_soc, 100.0), 0.0) * 2.36
    gain_w = max(min(delta_soc, 100.0 - init_soc), 0.0) * 2.36
    init_color = "#EF4444" if init_soc < 12.0 else "#38BDF8"
    low_soc_note = "DEEP DISCHARGE (<12%)" if init_soc < 12.0 else "SoC Awal Aman"

    # Posisi penunjuk meteran risiko termal (0 - 100 -> koordinat X pada bar 260px)
    temp_norm = min(max((ambient_temp - 24.0) / 13.0, 0.0), 1.0)
    risk_pos = int((0.55 * (theme["risk_score"] / 100.0) + 0.45 * temp_norm) * 244) + 18

    return _compact_html(f"""
    <div class="ev-card">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
            <span style="font-size:0.84rem;font-weight:700;color:#F8FAFC;letter-spacing:0.03em;">
                INDIKATOR PENGISIAN SEL BATERAI ({battery_cap:.2f} kWh • SoH {soh_pct:.1f}%)
            </span>
            <span style="font-family:'Fira Code',monospace;font-size:0.76rem;color:{init_color};font-weight:600;">
                {low_soc_note}
            </span>
        </div>
        <svg viewBox="0 0 290 64" width="100%" height="68" role="img" aria-label="Visualisasi pengisian baterai dari {init_soc:.1f}% ke {final_soc:.1f}%">
            <rect x="6" y="10" width="248" height="44" rx="8" fill="#0B1120" stroke="#475569" stroke-width="2"/>
            <rect x="256" y="23" width="9" height="18" rx="3" fill="#475569"/>
            <rect x="12" y="16" width="{init_w:.1f}" height="32" rx="4" fill="{init_color}"/>
            <rect x="{12 + init_w:.1f}" y="16" width="{gain_w:.1f}" height="32" rx="4" fill="#10B981" fill-opacity="0.88"/>
            <line x1="71" y1="12" x2="71" y2="52" stroke="#1E293B" stroke-width="1.5" stroke-dasharray="3,2"/>
            <line x1="130" y1="12" x2="130" y2="52" stroke="#1E293B" stroke-width="1.5" stroke-dasharray="3,2"/>
            <line x1="189" y1="12" x2="189" y2="52" stroke="#1E293B" stroke-width="1.5" stroke-dasharray="3,2"/>
        </svg>
        <div style="display:flex;justify-content:space-between;font-size:0.8rem;color:#CBD5E1;margin-top:2px;margin-bottom:16px;">
            <span>Awal: <strong style="font-family:'Fira Code',monospace;color:{init_color};">{init_soc:.1f}%</strong></span>
            <span>Penambahan: <strong style="font-family:'Fira Code',monospace;color:#10B981;">+{delta_soc:.1f}%</strong></span>
            <span>Target Akhir: <strong style="font-family:'Fira Code',monospace;color:#F8FAFC;">{final_soc:.1f}%</strong></span>
        </div>
        <div style="border-top:1px solid rgba(148,163,184,0.18);padding-top:14px;">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
                <span style="font-size:0.84rem;font-weight:700;color:#F8FAFC;letter-spacing:0.03em;">
                    METERAN TEKANAN TERMAL &amp; ELEKTROKIMIA
                </span>
                <span style="font-family:'Fira Code',monospace;font-size:0.82rem;color:{theme['accent']};font-weight:700;">
                    {ambient_temp:.1f}°C • Index {thermal_idx:.2f}
                </span>
            </div>
            <svg viewBox="0 0 280 54" width="100%" height="56" role="img" aria-label="Meteran risiko termal pada suhu {ambient_temp:.1f} derajat Celsius">
                <defs>
                    <linearGradient id="thermalGrad" x1="0%" y1="0%" x2="100%" y2="0%">
                        <stop offset="0%" stop-color="#10B981"/>
                        <stop offset="36%" stop-color="#38BDF8"/>
                        <stop offset="70%" stop-color="#F59E0B"/>
                        <stop offset="100%" stop-color="#EF4444"/>
                    </linearGradient>
                </defs>
                <rect x="18" y="18" width="244" height="12" rx="6" fill="url(#thermalGrad)"/>
                <circle cx="{risk_pos}" cy="24" r="9" fill="#0B1120" stroke="{theme['accent']}" stroke-width="3.5"/>
                <text x="18" y="46" fill="#94A3B8" font-size="9.5" font-family="Fira Code, monospace">24°C Sejuk</text>
                <text x="112" y="46" fill="#94A3B8" font-size="9.5" font-family="Fira Code, monospace">30°C Normal</text>
                <text x="206" y="46" fill="#FCA5A5" font-size="9.5" font-family="Fira Code, monospace">33°C+ Panas</text>
            </svg>
        </div>
    </div>
    """)


def render_probability_bars_html(classes: list[str], probs: list[float]) -> str:
    rows_html = []
    for cls_name, p in zip(classes, probs):
        pct = p * 100.0
        accent = TIER_THEMES[cls_name]["accent"]
        rows_html.append(
            f"""
            <div class="prob-row">
                <div class="prob-header">
                    <span>{html.escape(cls_name)}</span>
                    <span class="prob-num">{pct:.2f}%</span>
                </div>
                <div class="prob-track">
                    <div class="prob-fill" style="width:{max(pct, 0.8):.2f}%;background:{accent};"></div>
                </div>
            </div>
            """
        )
    return _compact_html(
        '<div class="ev-card">'
        '<div style="font-size:0.92rem;font-weight:700;color:#F8FAFC;margin-bottom:12px;">'
        "DISTRIBUSI PROBABILITAS KEYAKINAN MODEL (4 KELAS)"
        "</div>"
        + "".join(rows_html)
        + "</div>"
    )


def render_crisp_dm_cards_html() -> str:
    stages = [
        ("TAHAP 1 • BUSINESS", "Business Understanding", "Deteksi dini sesi pengisian berisiko overheat (Tier 4) guna mencegah degradasi katoda baterai EV di iklim tropis."),
        ("TAHAP 2 • DATA & EDA", "Data Understanding", "Audit 10.000 sesi SPKLU/SPBKLU: 0 missing value, deteksi rasio imbalance 4.7:1, dan pemetaan outlier kecepatan swap."),
        ("TAHAP 3 • PREPARATION", "Data Preparation & FE", "Split 80:20 anti-leakage, 4 fitur rekayasa (C-Rate, Delta SoC, Thermal Index, Rp/kWh), Extreme IQR Clipping, & SMOTE."),
        ("TAHAP 4 • MODELING", "Modeling & Tuning", "Adu 3 algoritma (Logistic Regression, Random Forest, HistGradientBoosting) via 5-Fold Stratified CV & Grid/Random Search."),
        ("TAHAP 5 • EVALUATION", "Evaluation & Error Analysis", "Random Forest unggul (Test Macro F1 = 0.9985, Tier-4 Recall = 100%), hanya 2 prediksi konservatif di ambang 32°C."),
        ("TAHAP 6 • DEPLOYMENT", "Streamlit Telemetry App", "Aplikasi web real-time dengan sinkronisasi kapasitas baterai otomatis yang menjamin konsistensi fisik input 100%."),
    ]
    cards = "".join(
        f"""
        <div class="crisp-card">
            <div class="crisp-step">{step}</div>
            <div class="crisp-title">{title}</div>
            <p class="crisp-desc">{desc}</p>
        </div>
        """
        for step, title, desc in stages
    )
    return _compact_html(f'<div class="crisp-grid">{cards}</div>')
