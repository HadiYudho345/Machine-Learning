# Proyek End-to-End Machine Learning (CRISP-DM): Prediksi Beban Stres Pengisian Baterai Motor Listrik (EV)

Proyek ini mengimplementasikan seluruh tahapan **CRISP-DM** (*Cross-Industry Standard Process for Data Mining*) pada dataset sesi pengisian dan penukaran baterai motor listrik di Indonesia (`10.000` baris, `26` kolom) untuk memprediksi tingkat risiko tekanan termal & elektrokimia baterai (**`charging_stress_tier`**).

## Struktur Direktori Proyek

```text
├── app.py                                      # Aplikasi Web Deployment (Streamlit)
├── requirements.txt                            # Daftar pustaka utama (kompatibel Streamlit Cloud)
├── runtime.txt / .python-version               # Versi Python 3.11 untuk deployment cloud
├── data/
│   └── indonesia_ev_motor_listrik_spklu_enriched.csv
├── models/
│   ├── best_ev_stress_pipeline.joblib          # Pipeline model terbaik (FE + Preprocessing + RF)
│   └── model_metadata.json                     # Metadata evaluasi & skema validasi input UI
├── notebooks/
│   └── CRISP_DM_EV_Charging_Stress.ipynb       # Notebook lengkap CRISP-DM (sudah dieksekusi)
├── reports/
│   ├── eda_summary.json                        # Ringkasan hasil EDA & kualitas data
│   ├── evaluation_summary.json                 # Ringkasan evaluasi 3 model & error analysis
│   └── figures/                                # Grafik visualisasi EDA & Evaluasi (01 - 07)
└── src/
    ├── features.py                             # Custom Transformer (EVFeatureEngineer & IQRClipper)
    ├── run_eda.py                              # Script pembuatan visualisasi EDA
    ├── train_and_evaluate.py                   # Script training, tuning (CV + SMOTE), & evaluasi
    └── build_notebook.py                       # Generator & eksekutor Jupyter Notebook
```

## Cara Menjalankan secara Online (Streamlit Community Cloud)

1. Buka [https://share.streamlit.io](https://share.streamlit.io) dan login menggunakan akun **GitHub**.
2. Klik **Create app** (atau **New app**).
3. Isi konfigurasi berikut:
   - **Repository:** `Azaleaaaaaaaaa/Machine-Learning`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Klik **Deploy!** — link publik akan aktif dalam 1–2 menit dan dapat diakses seluruh anggota kelompok maupun dosen tanpa instalasi.

## Cara Menjalankan di Laptop Anggota Kelompok (Lokal)

```bash
git clone https://github.com/Azaleaaaaaaaaa/Machine-Learning.git
cd Machine-Learning
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
