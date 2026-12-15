"""Sistem Komponen UI Editorial Minimalist (Terinspirasi Polestar, Linear, & Stripe).
Fokus pada kenyamanan mata (Warm Porcelain #F7F7F5), tipografi proporsional, garis struktural 1px,
serta penahanan warna hanya untuk indikator fungsional."""

from __future__ import annotations

import html


def _compact(raw: str) -> str:
    """Merapatkan baris HTML agar parser Markdown Streamlit tidak menganggapnya code block."""
    return "\n".join(line.strip() for line in raw.splitlines() if line.strip())


TIER_PROFILES = {
    "Tier 1 - Optimal Cold/Home Charging": {
        "code": "Tier 1",
        "headline": "Kondisi pengisian optimal",
        "summary": "Suhu sejuk dan arus pengisian stabil menjaga umur sel baterai tetap prima.",
        "advice": "Tidak diperlukan tindakan khusus. Pola pengisian seperti ini paling ideal untuk menjaga kesehatan baterai (SoH) jangka panjang.",
        "color": "#15803D",
        "soft_bg": "#F0FDF4",
    },
    "Tier 2 - Normal Fleet Operating": {
        "code": "Tier 2",
        "headline": "Operasional harian normal",
        "summary": "Beban suhu dan arus berada dalam batas wajar pemakaian harian.",
        "advice": "Aman untuk rutinitas harian. Usahakan mengisi ulang sebelum sisa baterai turun di bawah 15–20% agar sel tidak bekerja terlalu berat.",
        "color": "#1D4ED8",
        "soft_bg": "#EFF6FF",
    },
    "Tier 3 - Elevated Thermal Load": {
        "code": "Tier 3",
        "headline": "Beban panas mulai meningkat",
        "summary": "Kombinasi suhu udara cukup hangat atau pengisian dari sisa baterai tipis (<12%).",
        "advice": "Diamkan motor sekitar 10–15 menit di tempat teduh setelah berkendara sebelum mulai mengisi daya agar suhu sel turun lebih dulu.",
        "color": "#B45309",
        "soft_bg": "#FFFBEB",
    },
    "Tier 4 - Severe Fast-Charge/Overheat Stress": {
        "code": "Tier 4",
        "headline": "Tekanan panas tinggi pada baterai",
        "summary": "Fast-charging saat cuaca terik dan/atau kondisi baterai sangat kritis mempercepat keausan katoda.",
        "advice": "Sebaiknya tunda fast-charging hingga suhu lebih sejuk, batasi pengisian cukup sampai 80–85%, atau gunakan pengisian arus rendah (home charging).",
        "color": "#B91C1C",
        "soft_bg": "#FEF2F2",
    },
}


def get_editorial_css() -> str:
    return _compact("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

    :root {
        --canvas: #F7F7F5;
        --surface: #FFFFFF;
        --surface-muted: #F2F1ED;
        --ink: #18181B;
        --ink-secondary: #52525B;
        --ink-muted: #71717A;
        --line: #E4E3DD;
        --line-strong: #D1D0C9;
    }

    html, body, [class*="css"] {
        font-family: 'Instrument Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        color: var(--ink);
        -webkit-font-smoothing: antialiased;
    }

    /* Sembunyikan sidebar bawaan agar tampil seperti aplikasi web mandiri yang bersih */
    [data-testid="stSidebar"], [data-testid="collapsedControl"] {
        display: none !important;
    }

    .block-container {
        max-width: 1120px !important;
        padding-top: 2.2rem !important;
        padding-bottom: 3.5rem !important;
    }

    /* Merapikan tab bawaan Streamlit ala navigasi garis bawah Linear/Stripe */
    .stTabs [data-baseweb="tab-list"] {
        gap: 28px;
        border-bottom: 1px solid var(--line);
        padding-bottom: 0;
        background: transparent;
    }

    .stTabs [data-baseweb="tab"] {
        height: 42px;
        padding: 0 2px 10px 2px;
        font-size: 0.92rem;
        font-weight: 500;
        color: var(--ink-muted);
        background: transparent !important;
    }

    .stTabs [aria-selected="true"] {
        color: var(--ink) !important;
        font-weight: 600 !important;
    }

    /* Tombol skenario yang tenang dan taktil */
    .stButton > button {
        background: var(--surface) !important;
        color: var(--ink) !important;
        border: 1px solid var(--line) !important;
        border-radius: 8px !important;
        font-size: 0.84rem !important;
        font-weight: 500 !important;
        padding: 0.45rem 0.85rem !important;
        box-shadow: none !important;
        transition: border-color 140ms ease, background-color 140ms ease !important;
    }

    .stButton > button:hover {
        border-color: var(--ink) !important;
        background: var(--surface-muted) !important;
    }

    /* Kontainer kartu bersih tanpa bayangan berlebihan */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: var(--surface);
        border: 1px solid var(--line) !important;
        border-radius: 10px !important;
        padding: 20px 22px !important;
        box-shadow: none !important;
    }

    .app-header {
        display: flex;
        justify-content: space-between;
        align-items: flex-end;
        flex-wrap: wrap;
        gap: 16px;
        padding-bottom: 18px;
        margin-bottom: 8px;
    }

    .app-eyebrow {
        font-size: 0.76rem;
        font-weight: 500;
        color: var(--ink-muted);
        letter-spacing: 0.04em;
        text-transform: uppercase;
        margin-bottom: 4px;
    }

    .app-title {
        font-size: 1.65rem;
        font-weight: 600;
        letter-spacing: -0.025em;
        color: var(--ink);
        margin: 0;
        line-height: 1.2;
    }

    .app-meta {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        color: var(--ink-muted);
    }

    /* Panel Instrumen Utama (Polestar style) */
    .readout-card {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 10px;
        padding: 26px 28px;
    }

    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 600;
    }

    .status-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        display: inline-block;
    }

    .readout-headline {
        font-size: 1.75rem;
        font-weight: 600;
        letter-spacing: -0.025em;
        color: var(--ink);
        margin: 12px 0 6px 0;
        line-height: 1.22;
    }

    .readout-summary {
        font-size: 0.94rem;
        color: var(--ink-secondary);
        line-height: 1.55;
        margin: 0 0 22px 0;
    }

    /* Strip Spesifikasi Horizontal dengan garis vertikal tipis */
    .spec-strip {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        border-top: 1px solid var(--line);
        border-bottom: 1px solid var(--line);
        padding: 14px 0;
        margin: 20px 0;
        gap: 12px;
    }

    @media (max-width: 640px) {
        .spec-strip {
            grid-template-columns: repeat(2, 1fr);
        }
    }

    .spec-item {
        padding-right: 10px;
        border-right: 1px solid var(--line);
    }

    .spec-item:last-child {
        border-right: none;
    }

    .spec-label {
        font-size: 0.75rem;
        color: var(--ink-muted);
        margin-bottom: 4px;
    }

    .spec-value {
        font-family: 'JetBrains Mono', monospace;
        font-variant-numeric: tabular-nums;
        font-size: 1.08rem;
        font-weight: 600;
        color: var(--ink);
    }

    .spec-unit {
        font-size: 0.78rem;
        font-weight: 400;
        color: var(--ink-muted);
    }

    /* Instrumen Segmen Baterai Linear */
    .instrument-block {
        margin: 20px 0;
    }

    .instrument-header {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        margin-bottom: 8px;
    }

    .instrument-title {
        font-size: 0.84rem;
        font-weight: 500;
        color: var(--ink);
    }

    .instrument-meta {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        color: var(--ink-secondary);
    }

    .seg-bar {
        display: grid;
        grid-template-columns: repeat(25, 1fr);
        gap: 3px;
        height: 16px;
        margin-bottom: 7px;
    }

    .seg-cell {
        border-radius: 2px;
        height: 100%;
    }

    .instrument-legend {
        display: flex;
        justify-content: space-between;
        font-size: 0.76rem;
        color: var(--ink-muted);
        font-family: 'JetBrains Mono', monospace;
    }

    /* Bar Skala Suhu Minimalis */
    .temp-track-wrap {
        position: relative;
        height: 26px;
        margin-top: 6px;
    }

    .temp-track {
        position: absolute;
        top: 8px;
        left: 0;
        right: 0;
        height: 4px;
        background: var(--surface-muted);
        border-radius: 2px;
    }

    .temp-hot-zone {
        position: absolute;
        top: 8px;
        left: 69.2%;
        right: 0;
        height: 4px;
        background: #FECACA;
        border-radius: 0 2px 2px 0;
    }

    .temp-pin {
        position: absolute;
        top: 3px;
        width: 14px;
        height: 14px;
        border-radius: 50%;
        background: var(--ink);
        border: 2.5px solid var(--surface);
        box-shadow: 0 0 0 1px var(--ink);
        transform: translateX(-50%);
    }

    /* Catatan Rekomendasi Tenang */
    .advice-box {
        background: var(--surface-muted);
        border-radius: 8px;
        padding: 14px 16px;
        margin-top: 18px;
        font-size: 0.87rem;
        color: var(--ink-secondary);
        line-height: 1.55;
    }

    /* Daftar Probabilitas Bergaya Tabel Stripe */
    .prob-table {
        margin-top: 20px;
        border-top: 1px solid var(--line);
        padding-top: 14px;
    }

    .prob-row {
        display: grid;
        grid-template-columns: 1.6fr 2fr 58px;
        align-items: center;
        gap: 12px;
        padding: 6px 0;
        font-size: 0.82rem;
    }

    .prob-name {
        color: var(--ink-secondary);
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }

    .prob-name-active {
        color: var(--ink);
        font-weight: 600;
    }

    .prob-bar-bg {
        height: 5px;
        background: var(--surface-muted);
        border-radius: 99px;
        overflow: hidden;
    }

    .prob-bar-fg {
        height: 100%;
        border-radius: 99px;
    }

    .prob-pct {
        font-family: 'JetBrains Mono', monospace;
        font-variant-numeric: tabular-nums;
        text-align: right;
        color: var(--ink-secondary);
        font-size: 0.78rem;
    }

    /* Tahapan CRISP-DM Editorial List */
    .crisp-list {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 1px;
        background: var(--line);
        border: 1px solid var(--line);
        border-radius: 10px;
        overflow: hidden;
        margin-bottom: 24px;
    }

    @media (max-width: 768px) {
        .crisp-list {
            grid-template-columns: 1fr;
        }
    }

    .crisp-item {
        background: var(--surface);
        padding: 18px 20px;
    }

    .crisp-num {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.74rem;
        color: var(--ink-muted);
        margin-bottom: 6px;
    }

    .crisp-heading {
        font-size: 0.95rem;
        font-weight: 600;
        color: var(--ink);
        margin-bottom: 5px;
    }

    .crisp-body {
        font-size: 0.83rem;
        color: var(--ink-secondary);
        line-height: 1.5;
        margin: 0;
    }

    button:focus-visible, [role="tab"]:focus-visible, input:focus-visible {
        outline: 2px solid var(--ink) !important;
        outline-offset: 2px !important;
    }

    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
            transition: none !important;
            animation: none !important;
        }
    }
    </style>
    """)


def render_header_html(brand: str, infra: str) -> str:
    return _compact(f"""
    <div class="app-header">
        <div>
            <div class="app-eyebrow">Diagnostik Baterai Kendaraan Listrik · Indonesia</div>
            <h1 class="app-title">Kalkulator Beban Termal Pengisian EV</h1>
        </div>
        <div class="app-meta">
            {html.escape(brand)} · {html.escape(infra)}
        </div>
    </div>
    """)


def render_instrument_readout_html(
    pred_class: str,
    confidence_pct: float,
    classes: list[str],
    probs: list[float],
    init_soc: float,
    final_soc: float,
    battery_cap: float,
    soh_pct: float,
    energy_kwh: float,
    speed_kw: float,
    c_rate: float,
    cost_idr: float,
    ambient_temp: float,
) -> str:
    prof = TIER_PROFILES[pred_class]
    delta_soc = max(final_soc - init_soc, 0.0)

    # Bangun 25 segmen bar baterai presisi (tiap segmen = 4% SoC)
    segments = []
    init_seg_color = "#B91C1C" if init_soc < 12.0 else "#27272A"
    for i in range(25):
        seg_mid = (i + 0.5) * 4.0
        if seg_mid <= init_soc:
            bg = init_seg_color
        elif seg_mid <= final_soc:
            bg = prof["color"]
        else:
            bg = "#EBEAE4"
        segments.append(f'<div class="seg-cell" style="background:{bg};"></div>')
    seg_html = "".join(segments)

    # Posisi pin suhu pada rentang 24°C - 37°C
    temp_pct = min(max((ambient_temp - 24.0) / 13.0, 0.0), 1.0) * 100.0
    temp_note = "Zona panas (>33°C)" if ambient_temp >= 33.0 else ("Hangat" if ambient_temp >= 30.5 else "Sejuk / ideal")

    # Baris probabilitas 4 kelas bergaya tabel minimalis
    prob_rows = []
    for cls_name, p in zip(classes, probs):
        p_pct = p * 100.0
        is_active = cls_name == pred_class
        short_title = cls_name.replace(" - ", " · ")
        name_cls = "prob-name prob-name-active" if is_active else "prob-name"
        bar_color = prof["color"] if is_active else "#D4D3CC"
        prob_rows.append(
            f'<div class="prob-row">'
            f'<div class="{name_cls}">{html.escape(short_title)}</div>'
            f'<div class="prob-bar-bg"><div class="prob-bar-fg" style="width:{max(p_pct, 0.6):.1f}%;background:{bar_color};"></div></div>'
            f'<div class="prob-pct">{p_pct:.1f}%</div>'
            f'</div>'
        )

    return _compact(f"""
    <div class="readout-card">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
            <span class="status-pill" style="background:{prof['soft_bg']};color:{prof['color']};">
                <span class="status-dot" style="background:{prof['color']};"></span>
                {prof['code']} · Keyakinan {confidence_pct:.1f}%
            </span>
            <span style="font-family:'JetBrains Mono',monospace;font-size:0.76rem;color:#71717A;">
                Kapasitas {battery_cap:.2f} kWh · SoH {soh_pct:.1f}%
            </span>
        </div>

        <h2 class="readout-headline">{prof['headline']}</h2>
        <p class="readout-summary">{prof['summary']}</p>

        <div class="spec-strip">
            <div class="spec-item">
                <div class="spec-label">Energi masuk</div>
                <div class="spec-value">{energy_kwh:.2f} <span class="spec-unit">kWh</span></div>
            </div>
            <div class="spec-item">
                <div class="spec-label">Daya rata-rata</div>
                <div class="spec-value">{speed_kw:.2f} <span class="spec-unit">kW</span></div>
            </div>
            <div class="spec-item">
                <div class="spec-label">Laju arus (C-rate)</div>
                <div class="spec-value">{c_rate:.2f} <span class="spec-unit">C</span></div>
            </div>
            <div class="spec-item">
                <div class="spec-label">Estimasi biaya</div>
                <div class="spec-value"><span class="spec-unit">Rp</span> {int(cost_idr):,}</div>
            </div>
        </div>

        <div class="instrument-block">
            <div class="instrument-header">
                <span class="instrument-title">Rentang pengisian daya (SoC)</span>
                <span class="instrument-meta">+{delta_soc:.1f}% daya ditambahkan</span>
            </div>
            <div class="seg-bar" role="img" aria-label="Bar baterai dari {init_soc:.1f}% hingga {final_soc:.1f}%">
                {seg_html}
            </div>
            <div class="instrument-legend">
                <span>Awal {init_soc:.1f}%{" (Kritis)" if init_soc < 12.0 else ""}</span>
                <span>Target {final_soc:.1f}%</span>
            </div>
        </div>

        <div class="instrument-block" style="margin-top:22px;">
            <div class="instrument-header">
                <span class="instrument-title">Suhu lingkungan saat pengisian</span>
                <span class="instrument-meta">{ambient_temp:.1f} °C · {temp_note}</span>
            </div>
            <div class="temp-track-wrap" role="img" aria-label="Indikator suhu {ambient_temp:.1f} derajat Celsius">
                <div class="temp-track"></div>
                <div class="temp-hot-zone"></div>
                <div class="temp-pin" style="left:{temp_pct:.1f}%;"></div>
            </div>
            <div class="instrument-legend">
                <span>24°C</span>
                <span>30°C</span>
                <span>33°C batas panas</span>
                <span>37°C</span>
            </div>
        </div>

        <div class="advice-box">
            <strong style="color:#18181B;font-weight:600;">Saran perawatan:</strong> {prof['advice']}
        </div>

        <div class="prob-table">
            <div style="font-size:0.76rem;color:#71717A;margin-bottom:6px;">Rincian probabilitas model (Random Forest)</div>
            {"".join(prob_rows)}
        </div>
    </div>
    """)


def render_crisp_dm_editorial_html() -> str:
    items = [
        ("01 / Business Understanding", "Tujuan & Risiko Baterai", "Mencegah penurunan umur baterai (SoH) akibat kebiasaan fast-charging saat suhu udara tinggi dan baterai kritis."),
        ("02 / Data Understanding", "10.000 Sesi Pengisian", "Data telemetri SPKLU, SPBKLU, dan pengisian rumah di 38 provinsi Indonesia tanpa nilai kosong (0 missing value)."),
        ("03 / Data Preparation", "Rekayasa Fitur & SMOTE", "Pemisahan 80:20 anti-leakage, pembuatan 4 fitur fisik (C-Rate, Delta SoC, Indeks Termal, Rp/kWh), serta penyeimbangan kelas."),
        ("04 / Modeling & Tuning", "Perbandingan 3 Algoritma", "Menguji Logistic Regression, Random Forest, dan HistGradientBoosting dengan 5-Fold Stratified Cross-Validation."),
        ("05 / Evaluation", "Akurasi & Analisis Batas", "Random Forest mencapai Macro F1 0,9985 dan Recall 100% pada risiko panas tinggi (Tier 4), dengan hanya 2 selisih di suhu ambang 32°C."),
        ("06 / Deployment", "Simulasi Konsisten", "Antarmuka kalkulator interaktif yang menyinkronkan kapasitas baterai pabrikan secara otomatis agar input selalu realistis."),
    ]
    cells = "".join(
        f'<div class="crisp-item">'
        f'<div class="crisp-num">{num}</div>'
        f'<div class="crisp-heading">{title}</div>'
        f'<p class="crisp-body">{body}</p>'
        f'</div>'
        for num, title, body in items
    )
    return _compact(f'<div class="crisp-list">{cells}</div>')
