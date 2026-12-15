"""Custom scikit-learn transformers untuk Feature Engineering dan Outlier Handling."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

# Kolom yang dibuang untuk mencegah data leakage & redundansi hilir
DROPPED_COLUMNS = [
    "charging_session_id",            # ID unik sesi (bukan fitur prediktif)
    "cot_ev_fleet_energy_rationale",  # Narasi hasil evaluasi akhir (Data Leakage eksplisit)
    "confidence_score",               # Skor keyakinan pelabelan sistem (Data Leakage metadata)
    "primary_range_anxiety_trigger",  # Label evaluasi paralel hilir (Data Leakage)
    "spklu_grid_demand_impact_score", # Skor evaluasi beban PLN hilir (Data Leakage)
    "cost_savings_vs_pertalite_idr",  # Turunan ekonomi dari jarak tempuh harian (kolinear)
    "co2_emission_avoided_kg",        # Turunan emisi dari jarak tempuh harian (kolinear)
]

TARGET_COLUMN = "charging_stress_tier"

CITY_TIER_ORDER = [
    "Tier 1 Metropolitan Jabodetabek & Surabaya",
    "Tier 2 Bandung Raya & Gerbangkertosusila",
    "Tier 3 Kota Sedang Nusantara",
    "Tier 4 Wilayah Berkembang",
]

ORDINAL_FEATURES = ["city_tier"]

NOMINAL_FEATURES = [
    "province",
    "vehicle_brand_model",
    "user_segment",
    "charging_infrastructure_type",
    "payment_method",
    "peak_charging_hour",
]

RAW_NUMERICAL_FEATURES = [
    "battery_capacity_kwh",
    "initial_soc_pct",
    "final_soc_pct",
    "energy_consumed_kwh",
    "charging_duration_minutes",
    "charging_cost_idr",
    "daily_travel_distance_km",
    "ambient_temperature_celsius",
    "energy_efficiency_kwh_per_km",
    "battery_health_soh_pct",
    "effective_charging_speed_kw",
]

ENGINEERED_NUMERICAL_FEATURES = [
    "soc_delta_pct",
    "c_rate_effective",
    "thermal_soc_stress_index",
    "cost_per_kwh_idr",
]

ALL_NUMERICAL_FEATURES = RAW_NUMERICAL_FEATURES + ENGINEERED_NUMERICAL_FEATURES


class EVFeatureEngineer(BaseEstimator, TransformerMixin):
    """Menambahkan fitur rekayasa domain elektrokimia & operasional EV secara konsisten."""

    def fit(self, X: pd.DataFrame, y=None):
        self.is_fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        # 1. Selisih pengisian State of Charge (%)
        df["soc_delta_pct"] = df["final_soc_pct"] - df["initial_soc_pct"]
        # 2. Effective C-Rate: rasio daya pengisian (kW) terhadap kapasitas baterai (kWh)
        df["c_rate_effective"] = df["effective_charging_speed_kw"] / np.maximum(
            df["battery_capacity_kwh"], 0.1
        )
        # 3. Indeks tekanan termal saat SoC awal rendah (interaksi suhu tinggi & deep discharge)
        df["thermal_soc_stress_index"] = df["ambient_temperature_celsius"] / (
            df["initial_soc_pct"] + 1.0
        )
        # 4. Tarif efektif per kWh (Rp/kWh)
        df["cost_per_kwh_idr"] = df["charging_cost_idr"] / np.maximum(
            df["energy_consumed_kwh"], 0.05
        )
        return df


class IQRClipper(BaseEstimator, TransformerMixin):
    """Membatasi nilai outlier ekstrem menggunakan batas bawah/atas berbasis IQR (Winsorizing).

    Hanya di-fit pada data training untuk mencegah data leakage ke validation/test set.
    Menggunakan factor=3.0 (extreme IQR) agar variasi alami antar infrastruktur
    (mis. SPBKLU Battery Swap vs Home Charging) tidak terhapus secara berlebihan.
    """

    def __init__(self, factor: float = 3.0):
        self.factor = factor

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(arr, 25, axis=0)
        q3 = np.nanpercentile(arr, 75, axis=0)
        iqr = q3 - q1
        # Jika IQR == 0 pada suatu kolom, jangan lakukan clipping pada kolom tersebut
        self.lower_bounds_ = np.where(iqr > 0, q1 - self.factor * iqr, -np.inf)
        self.upper_bounds_ = np.where(iqr > 0, q3 + self.factor * iqr, np.inf)
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float)
        return np.clip(arr, self.lower_bounds_, self.upper_bounds_)

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            return np.asarray([f"x{i}" for i in range(len(self.lower_bounds_))], dtype=object)
        return np.asarray(input_features, dtype=object)


def build_column_transformer(iqr_factor: float = 3.0) -> ColumnTransformer:
    """Membangun ColumnTransformer (IQR Clip, Scaling, Ordinal, One-Hot) untuk fitur EV."""
    num_pipeline = Pipeline(
        steps=[
            ("iqr_clipper", IQRClipper(factor=iqr_factor)),
            ("scaler", StandardScaler()),
        ]
    )

    ord_encoder = OrdinalEncoder(
        categories=[CITY_TIER_ORDER],
        handle_unknown="use_encoded_value",
        unknown_value=-1,
    )

    nom_encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False,
    )

    return ColumnTransformer(
        transformers=[
            ("num", num_pipeline, ALL_NUMERICAL_FEATURES),
            ("ord", ord_encoder, ORDINAL_FEATURES),
            ("nom", nom_encoder, NOMINAL_FEATURES),
        ],
        remainder="drop",
    )


def build_preprocessor(iqr_factor: float = 3.0) -> Pipeline:
    """Membangun pipeline Feature Engineering + Preprocessing standalone."""
    return Pipeline(
        steps=[
            ("feature_engineer", EVFeatureEngineer()),
            ("column_transformer", build_column_transformer(iqr_factor=iqr_factor)),
        ]
    )
