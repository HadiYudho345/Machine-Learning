"""Aplikasi Web Simulasi Beban Termal Pengisian Baterai EV.
Desain Editorial Minimalist (terinspirasi Polestar, Linear, & Stripe) yang tenang,
ringkas dalam satu pandangan layar, dan fokus pada kejelasan data."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import altair as alt
import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.features import DROPPED_COLUMNS, EVFeatureEngineer, TARGET_COLUMN, build_column_transformer
from src.ui_components import (
    get_editorial_css,
    render_crisp_dm_editorial_html,
    render_header_html,
    render_instrument_readout_html,
)

DATA_PATH = BASE_DIR / "data" / "indonesia_ev_motor_listrik_spklu_enriched.csv"
MODEL_PATH = BASE_DIR / "models" / "best_ev_stress_pipeline.joblib"
META_PATH = BASE_DIR / "models" / "model_metadata.json"
FIG_DIR = BASE_DIR / "reports" / "figures"

st.set_page_config(
    page_title="Kalkulator Beban Termal Baterai EV",
    layout="wide",
    initial_sidebar_state="collapsed",
)

TIER_DOMAIN = [
    "Tier 1 - Optimal Cold/Home Charging",
    "Tier 2 - Normal Fleet Operating",
    "Tier 3 - Elevated Thermal Load",
    "Tier 4 - Severe Fast-Charge/Overheat Stress",
]
TIER_PIGMENTS = ["#15803D", "#1D4ED8", "#B45309", "#B91C1C"]

DEFAULT_TARIFF_PER_KWH = {
    "Home Charging PLN Rumah Tangga": 1550.0,
    "Commercial Fleet Depot Depot": 1800.0,
    "SPKLU Fast Charging Publik": 3400.0,
    "SPBKLU Battery Swap Station": 9000.0,
}

PRESETS = {
    "home": {
        "label": "Contoh: Cas Rumah Malam",
        "values": {
            "province": "DI Yogyakarta",
            "city_tier": "Tier 3 Kota Sedang Nusantara",
            "vehicle_brand_model": "Gesits Raya G1",
            "user_segment": "Komuter Harian Pekerja",
            "charging_infrastructure_type": "Home Charging PLN Rumah Tangga",
            "payment_method": "Token Listrik Prabayar Rumah",
            "peak_charging_hour": "Night Home Charging 22:00-05:00",
            "initial_soc_pct": 24.0,
            "final_soc_pct": 100.0,
            "charging_duration_minutes": 165,
            "ambient_temperature_celsius": 25.2,
            "daily_travel_distance_km": 42.0,
            "battery_health_soh_pct": 98.0,
        },
    },
    "swap": {
        "label": "Contoh: Tukar Baterai Harian",
        "values": {
            "province": "DKI Jakarta",
            "city_tier": "Tier 1 Metropolitan Jabodetabek & Surabaya",
            "vehicle_brand_model": "Smoot Zuzu Battery-Swap",
            "user_segment": "Driver Ojek Online Komersial",
            "charging_infrastructure_type": "SPBKLU Battery Swap Station",
            "payment_method": "Langganan Kuota Swap Baterai",
            "peak_charging_hour": "Evening Peak 17:00-21:00",
            "initial_soc_pct": 25.0,
            "final_soc_pct": 99.0,
            "charging_duration_minutes": 2,
            "ambient_temperature_celsius": 28.8,
            "daily_travel_distance_km": 115.0,
            "battery_health_soh_pct": 94.5,
        },
    },
    "fast_hot": {
        "label": "Contoh: Fast Charging Siang Terik",
        "values": {
            "province": "Jawa Timur",
            "city_tier": "Tier 1 Metropolitan Jabodetabek & Surabaya",
            "vehicle_brand_model": "Polytron Fox-R",
            "user_segment": "Driver Ojek Online Komersial",
            "charging_infrastructure_type": "SPKLU Fast Charging Publik",
            "payment_method": "PLN Mobile E-Wallet",
            "peak_charging_hour": "Afternoon Commute 12:00-15:00",
            "initial_soc_pct": 7.0,
            "final_soc_pct": 92.5,
            "charging_duration_minutes": 48,
            "ambient_temperature_celsius": 34.8,
            "daily_travel_distance_km": 145.0,
            "battery_health_soh_pct": 90.5,
        },
    },
}


def style_editorial_chart(chart: alt.Chart) -> alt.Chart:
    """Menyelaraskan tampilan grafik Altair dengan permukaan putih matte dan tipografi halaman."""
    return (
        chart.configure(background="#FFFFFF")
        .configure_view(strokeWidth=0)
        .configure_axis(
            gridColor="#EFECE6",
            domainColor="#D4D3CC",
            tickColor="#D4D3CC",
            labelColor="#52525B",
            titleColor="#18181B",
            labelFontSize=11,
            titleFontSize=12,
            titleFontWeight=500,
        )
        .configure_legend(
            labelColor="#52525B",
            titleColor="#18181B",
            labelFontSize=11,
            titleFontSize=11,
            orient="bottom",
        )
        .configure_title(
            color="#18181B",
            fontSize=13,
            fontWeight=600,
            anchor="start",
        )
    )


@st.cache_resource
def load_artifacts():
    metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
    try:
        pipeline = joblib.load(MODEL_PATH)
    except Exception:
        from imblearn.over_sampling import SMOTE
        from imblearn.pipeline import Pipeline as ImbPipeline
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import train_test_split

        df = pd.read_csv(DATA_PATH)
        X = df.drop(columns=DROPPED_COLUMNS + [TARGET_COLUMN])
        y = df[TARGET_COLUMN]
        X_train, _, y_train, _ = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
        pipeline = ImbPipeline(
            steps=[
                ("feature_engineer", EVFeatureEngineer()),
                ("column_transformer", build_column_transformer(iqr_factor=3.0)),
                ("smote", SMOTE(random_state=42)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300, max_depth=15, max_features=0.5,
                        min_samples_split=2, min_samples_leaf=1, random_state=42, n_jobs=-1,
                    ),
                ),
            ]
        )
        pipeline.fit(X_train, y_train)
    return pipeline, metadata


@st.cache_data
def load_dataset() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def set_preset(preset_key: str):
    for k, v in PRESETS[preset_key]["values"].items():
        st.session_state[k] = v


def init_state():
    for k, v in PRESETS["swap"]["values"].items():
        if k not in st.session_state:
            st.session_state[k] = v


def render_simulator_tab(pipeline, ui_opts: dict):
    # Baris tombol contoh cepat (1 klik tanpa scroll)
    b_col1, b_col2, b_col3, _ = st.columns([1.05, 1.15, 1.25, 1.3])
    b_col1.button(PRESETS["home"]["label"], on_click=set_preset, args=("home",), use_container_width=True)
    b_col2.button(PRESETS["swap"]["label"], on_click=set_preset, args=("swap",), use_container_width=True)
    b_col3.button(PRESETS["fast_hot"]["label"], on_click=set_preset, args=("fast_hot",), use_container_width=True)

    col_ctrl, col_readout = st.columns([0.95, 1.35], gap="large")

    with col_ctrl:
        with st.container(border=True):
            st.markdown("**Parameter pengisian**")
            brand = st.selectbox("Merek & model motor", ui_opts["vehicle_brands"], key="vehicle_brand_model")
            battery_cap = float(ui_opts["brand_capacity_kwh"][brand])
            default_eff = float(ui_opts["brand_efficiency_kwh_per_km"][brand])
            st.caption(f"Spesifikasi: {battery_cap:.2f} kWh · efisiensi {default_eff:.4f} kWh/km")

            infra = st.selectbox("Tempat pengisian", ui_opts["infrastructure_types"], key="charging_infrastructure_type")
            peak_hour = st.selectbox("Waktu pengisian", ui_opts["peak_hours"], key="peak_charging_hour")
            ambient_temp = st.slider("Suhu udara sekitar (°C)", 24.0, 37.0, step=0.1, key="ambient_temperature_celsius")

            s1, s2 = st.columns(2)
            init_soc = s1.slider("Baterai awal (%)", 5.0, 35.0, step=0.5, key="initial_soc_pct")
            final_soc = s2.slider("Target akhir (%)", 85.0, 100.0, step=0.5, key="final_soc_pct")

            duration_min = st.number_input("Durasi pengisian / tukar baterai (menit)", 1, 240, step=1, key="charging_duration_minutes")

            soc_delta = max(final_soc - init_soc, 1.0)
            auto_energy = round(1.10 * battery_cap * (soc_delta / 100.0), 2)
            auto_speed = round(auto_energy / (float(duration_min) / 60.0), 2)
            auto_cost = 12000.0 if infra == "SPBKLU Battery Swap Station" else float(
                max(2500, min(14000, round((auto_energy * DEFAULT_TARIFF_PER_KWH.get(infra, 2500.0)) / 100.0) * 100))
            )

            with st.expander("Konteks lokasi, pengguna & kalibrasi daya"):
                user_seg = st.selectbox("Segmen pengguna", ui_opts["user_segments"], key="user_segment")
                province = st.selectbox("Provinsi", ui_opts["provinces"], key="province")
                city_tier = st.selectbox("Kategori wilayah", ui_opts["city_tiers"], key="city_tier")
                payment = st.selectbox("Metode pembayaran", ui_opts["payment_methods"], key="payment_method")
                daily_km = st.slider("Jarak tempuh harian (km)", 15.0, 180.0, step=1.0, key="daily_travel_distance_km")
                soh_pct = st.slider("Kesehatan baterai / SoH (%)", 84.5, 100.0, step=0.5, key="battery_health_soh_pct")

                manual = st.checkbox("Sesuaikan angka daya & biaya secara manual", value=False)
                if manual:
                    energy_kwh = st.number_input("Energi masuk (kWh)", 0.5, 5.0, float(auto_energy), 0.05)
                    eff_speed_kw = st.number_input("Daya rata-rata (kW)", 0.3, 105.0, float(auto_speed), 0.1)
                    cost_idr = st.number_input("Biaya sesi (Rp)", 2500.0, 20000.0, float(auto_cost), 500.0)
                    eff_kwh_km = st.number_input("Konsumsi (kWh/km)", 0.020, 0.045, float(default_eff), 0.001, format="%.4f")
                else:
                    energy_kwh, eff_speed_kw, cost_idr, eff_kwh_km = auto_energy, auto_speed, auto_cost, default_eff

    row_dict = {
        "province": province,
        "city_tier": city_tier,
        "vehicle_brand_model": brand,
        "user_segment": user_seg,
        "charging_infrastructure_type": infra,
        "battery_capacity_kwh": battery_cap,
        "initial_soc_pct": float(init_soc),
        "final_soc_pct": float(final_soc),
        "energy_consumed_kwh": float(energy_kwh),
        "charging_duration_minutes": int(duration_min),
        "charging_cost_idr": float(cost_idr),
        "payment_method": payment,
        "daily_travel_distance_km": float(daily_km),
        "ambient_temperature_celsius": float(ambient_temp),
        "peak_charging_hour": peak_hour,
        "energy_efficiency_kwh_per_km": float(eff_kwh_km),
        "battery_health_soh_pct": float(soh_pct),
        "effective_charging_speed_kw": float(eff_speed_kw),
    }

    with col_readout:
        if final_soc <= init_soc:
            st.error("Target baterai akhir harus lebih tinggi dibandingkan persentase baterai awal.")
            return

        input_df = pd.DataFrame([row_dict])[ui_opts["feature_columns_order"]]
        eng_df = EVFeatureEngineer().transform(input_df)
        pred_class = pipeline.predict(input_df)[0]
        pred_proba = list(pipeline.predict_proba(input_df)[0])
        classes = list(pipeline.classes_)
        top_conf = max(pred_proba) * 100.0

        st.markdown(
            render_instrument_readout_html(
                pred_class=pred_class,
                confidence_pct=top_conf,
                classes=classes,
                probs=pred_proba,
                init_soc=row_dict["initial_soc_pct"],
                final_soc=row_dict["final_soc_pct"],
                battery_cap=battery_cap,
                soh_pct=row_dict["battery_health_soh_pct"],
                energy_kwh=row_dict["energy_consumed_kwh"],
                speed_kw=row_dict["effective_charging_speed_kw"],
                c_rate=float(eng_df["c_rate_effective"].iloc[0]),
                cost_idr=row_dict["charging_cost_idr"],
                ambient_temp=row_dict["ambient_temperature_celsius"],
            ),
            unsafe_allow_html=True,
        )


def render_data_tab(df: pd.DataFrame):
    st.markdown("##### Ringkasan tahapan proyek (CRISP-DM)")
    st.markdown(render_crisp_dm_editorial_html(), unsafe_allow_html=True)

    st.markdown("##### Eksplorasi data pengisian motor listrik")
    f1, f2 = st.columns(2)
    brands = sorted(df["vehicle_brand_model"].unique())
    infras = sorted(df["charging_infrastructure_type"].unique())
    sel_b = f1.multiselect("Merek motor", brands, default=brands)
    sel_i = f2.multiselect("Jenis infrastruktur", infras, default=infras)

    sub = df[df["vehicle_brand_model"].isin(sel_b) & df["charging_infrastructure_type"].isin(sel_i)]
    if sub.empty:
        st.warning("Pilih minimal satu merek motor dan satu jenis infrastruktur untuk melihat grafik.")
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Jumlah sesi", f"{len(sub):,}")
    m2.metric("Rata-rata suhu", f"{sub['ambient_temperature_celsius'].mean():.1f} °C")
    m3.metric("Rata-rata SoH baterai", f"{sub['battery_health_soh_pct'].mean():.1f}%")
    m4.metric("Sesi risiko tinggi (Tier 4)", f"{(sub[TARGET_COLUMN] == TIER_DOMAIN[3]).mean() * 100:.1f}%")

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True):
            agg = sub.groupby(["charging_infrastructure_type", TARGET_COLUMN]).size().reset_index(name="sesi")
            ch1 = (
                alt.Chart(agg)
                .mark_bar(cornerRadiusEnd=2)
                .encode(
                    x=alt.X("sesi:Q", stack="normalize", title="Proporsi sesi", axis=alt.Axis(format="%")),
                    y=alt.Y("charging_infrastructure_type:N", title=None),
                    color=alt.Color(f"{TARGET_COLUMN}:N", title="Kategori beban", scale=alt.Scale(domain=TIER_DOMAIN, range=TIER_PIGMENTS)),
                    tooltip=["charging_infrastructure_type", TARGET_COLUMN, "sesi"],
                )
                .properties(height=270, title="Distribusi beban termal per infrastruktur")
            )
            st.altair_chart(style_editorial_chart(ch1), use_container_width=True)

    with c2:
        with st.container(border=True):
            samp = sub.sample(min(850, len(sub)), random_state=42)
            ch2 = (
                alt.Chart(samp)
                .mark_circle(size=44, opacity=0.72)
                .encode(
                    x=alt.X("ambient_temperature_celsius:Q", title="Suhu udara (°C)", scale=alt.Scale(domain=[23.5, 37.0])),
                    y=alt.Y("initial_soc_pct:Q", title="Baterai awal / SoC (%)", scale=alt.Scale(domain=[4.0, 36.0])),
                    color=alt.Color(f"{TARGET_COLUMN}:N", title="Kategori beban", scale=alt.Scale(domain=TIER_DOMAIN, range=TIER_PIGMENTS)),
                    tooltip=["vehicle_brand_model", "charging_infrastructure_type", "ambient_temperature_celsius", "initial_soc_pct", TARGET_COLUMN],
                )
                .properties(height=270, title="Peta suhu udara terhadap sisa baterai awal")
            )
            st.altair_chart(style_editorial_chart(ch2), use_container_width=True)

    with st.expander("Tampilkan cuplikan tabel data mentah (25 baris pertama)"):
        st.dataframe(sub.head(25), use_container_width=True)


def render_evaluation_tab(meta: dict):
    st.markdown("##### Perbandingan tiga algoritma Machine Learning")
    rows, plot_rows = [], []
    for r in meta["models_comparison"]:
        ci = r["test_macro_f1_ci95"]
        rows.append({
            "Model": r["model_name"],
            "Pencarian Parameter": r["tuning_method"],
            "CV Macro F1 (Awal)": r["untuned_cv_macro_f1"],
            "CV Macro F1 (Tuned)": r["tuned_cv_macro_f1"],
            "Akurasi Uji": r["test_accuracy"],
            "Macro F1 Uji": r["test_macro_f1"],
            "Rentang 95% CI": f"{ci[0]:.4f} – {ci[1]:.4f}",
            "Recall Tier 4": r["tier4_severe_recall"],
        })
        for lbl, val in [
            ("CV Macro F1", r["tuned_cv_macro_f1"]),
            ("Test Macro F1", r["test_macro_f1"]),
            ("Recall Tier 4", r["tier4_severe_recall"]),
        ]:
            plot_rows.append({"Model": r["model_name"], "Metrik": lbl, "Skor": val})

    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    g1, g2 = st.columns(2, gap="medium")
    with g1:
        with st.container(border=True):
            ch_eval = (
                alt.Chart(pd.DataFrame(plot_rows))
                .mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2)
                .encode(
                    x=alt.X("Metrik:N", title=None, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Skor:Q", title="Skor (0,80 – 1,00)", scale=alt.Scale(domain=[0.80, 1.01])),
                    color=alt.Color("Model:N", scale=alt.Scale(range=["#71717A", "#18181B", "#B45309"])),
                    xOffset="Model:N",
                    tooltip=["Model", "Metrik", alt.Tooltip("Skor:Q", format=".4f")],
                )
                .properties(height=260, title="Performa model pada 2.000 data uji")
            )
            st.altair_chart(style_editorial_chart(ch_eval), use_container_width=True)

    with g2:
        with st.container(border=True):
            imp = pd.DataFrame(meta["feature_importance"]).query("importance_mean > 0").head(6)
            ch_imp = (
                alt.Chart(imp)
                .mark_bar(color="#18181B", cornerRadiusEnd=2)
                .encode(
                    x=alt.X("importance_mean:Q", title="Kontribusi terhadap Macro F1"),
                    y=alt.Y("feature:N", sort="-x", title=None),
                    tooltip=["feature", alt.Tooltip("importance_mean:Q", format=".4f")],
                )
                .properties(height=260, title="Faktor penentu utama (Permutation Importance)")
            )
            st.altair_chart(style_editorial_chart(ch_imp), use_container_width=True)

    err = meta["error_analysis"]
    with st.container(border=True):
        st.markdown(f"**Catatan analisis kesalahan ({err['total_errors']} selisih dari {err['test_samples']:,} data uji · {err['error_rate_pct']}%)**")
        st.write(
            "Model **Random Forest** berhasil mengenali **100% kasus risiko panas tinggi (Tier 4)** tanpa ada yang terlewat. "
            "Dua prediksi yang meleset terjadi pada sesi *Fast Charging* dengan baterai sangat tipis (~10,4%) pada suhu perbatasan "
            "`31,9 °C` dan `32,1 °C` (mendekati ambang panas 33 °C), di mana model memberikan peringatan konservatif ke Tier 4."
        )
        if err["sample_misclassifications"]:
            st.dataframe(pd.DataFrame(err["sample_misclassifications"]), use_container_width=True, hide_index=True)
        if (FIG_DIR / "06_confusion_matrices.png").exists():
            with st.expander("Lihat matriks konfusi (Confusion Matrix) ketiga algoritma"):
                st.image(str(FIG_DIR / "06_confusion_matrices.png"))


def main():
    st.markdown(get_editorial_css(), unsafe_allow_html=True)
    if not META_PATH.exists():
        st.error("File metadata model belum tersedia. Jalankan `python src/train_and_evaluate.py` terlebih dahulu.")
        return

    pipeline, meta = load_artifacts()
    ui_opts = meta["ui_options"]
    init_state()

    st.markdown(
        render_header_html(
            brand=st.session_state["vehicle_brand_model"],
            infra=st.session_state["charging_infrastructure_type"],
        ),
        unsafe_allow_html=True,
    )

    tab_sim, tab_data, tab_eval = st.tabs([
        "Simulasi Pengisian",
        "Data & Metodologi",
        "Perbandingan Model",
    ])

    with tab_sim:
        render_simulator_tab(pipeline, ui_opts)
    with tab_data:
        render_data_tab(load_dataset())
    with tab_eval:
        render_evaluation_tab(meta)


if __name__ == "__main__":
    main()
