"""Streamlit Early Warning System for Jaya Jaya Institut Student Dropout Prediction."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "dropout_model.joblib"
METADATA_PATH = BASE_DIR / "model" / "model_metadata.json"
DEFAULT_DATA_URL = (
    "https://raw.githubusercontent.com/dicodingacademy/dicoding_dataset/main/students_performance/data.csv"
)

COURSE_MAP: dict[int, str] = {
    33: "Biofuel Production Technologies",
    171: "Animation and Multimedia Design",
    8014: "Social Service (Evening Attendance)",
    9003: "Agronomy",
    9070: "Communication Design",
    9085: "Veterinary Nursing",
    9119: "Informatics Engineering",
    9130: "Equinculture",
    9147: "Management",
    9238: "Social Service",
    9254: "Tourism",
    9500: "Nursing",
    9556: "Oral Hygiene",
    9670: "Advertising and Marketing Management",
    9773: "Journalism and Communication",
    9853: "Basic Education",
    9991: "Management (Evening Attendance)",
}

MARITAL_MAP: dict[int, str] = {
    1: "Single",
    2: "Married",
    3: "Widower",
    4: "Divorced",
    5: "Facto Union",
    6: "Legally Separated",
}

PRESET_PROFILES: dict[str, dict[str, int | float]] = {
    "Risiko Tinggi (Contoh Kasus Dropout)": {
        "Course": 9119,
        "Daytime_evening_attendance": 0,
        "Marital_status": 1,
        "Gender": 1,
        "Age_at_enrollment": 24,
        "Displaced": 0,
        "Debtor": 1,
        "Tuition_fees_up_to_date": 0,
        "Scholarship_holder": 0,
        "Previous_qualification_grade": 122.0,
        "Admission_grade": 118.0,
        "Curricular_units_1st_sem_enrolled": 6,
        "Curricular_units_1st_sem_evaluations": 4,
        "Curricular_units_1st_sem_approved": 1,
        "Curricular_units_1st_sem_grade": 9.5,
        "Curricular_units_2nd_sem_enrolled": 6,
        "Curricular_units_2nd_sem_evaluations": 2,
        "Curricular_units_2nd_sem_approved": 0,
        "Curricular_units_2nd_sem_grade": 0.0,
    },
    "Risiko Sedang (Perlu Monitoring)": {
        "Course": 9147,
        "Daytime_evening_attendance": 1,
        "Marital_status": 1,
        "Gender": 0,
        "Age_at_enrollment": 18,
        "Displaced": 1,
        "Debtor": 0,
        "Tuition_fees_up_to_date": 1,
        "Scholarship_holder": 1,
        "Previous_qualification_grade": 123.0,
        "Admission_grade": 115.3,
        "Curricular_units_1st_sem_enrolled": 5,
        "Curricular_units_1st_sem_evaluations": 9,
        "Curricular_units_1st_sem_approved": 3,
        "Curricular_units_1st_sem_grade": 13.0,
        "Curricular_units_2nd_sem_enrolled": 5,
        "Curricular_units_2nd_sem_evaluations": 11,
        "Curricular_units_2nd_sem_approved": 3,
        "Curricular_units_2nd_sem_grade": 11.0,
    },
    "Risiko Rendah (Performa Stabil)": {
        "Course": 9500,
        "Daytime_evening_attendance": 1,
        "Marital_status": 1,
        "Gender": 0,
        "Age_at_enrollment": 19,
        "Displaced": 1,
        "Debtor": 0,
        "Tuition_fees_up_to_date": 1,
        "Scholarship_holder": 1,
        "Previous_qualification_grade": 142.0,
        "Admission_grade": 138.0,
        "Curricular_units_1st_sem_enrolled": 6,
        "Curricular_units_1st_sem_evaluations": 6,
        "Curricular_units_1st_sem_approved": 6,
        "Curricular_units_1st_sem_grade": 14.2,
        "Curricular_units_2nd_sem_enrolled": 6,
        "Curricular_units_2nd_sem_evaluations": 6,
        "Curricular_units_2nd_sem_approved": 6,
        "Curricular_units_2nd_sem_grade": 14.6,
    },
}

FEATURE_LABELS: dict[str, str] = {
    "Course": "Program Studi",
    "Daytime_evening_attendance": "Jadwal Kuliah (Pagi/Malam)",
    "Marital_status": "Status Pernikahan",
    "Gender": "Jenis Kelamin",
    "Age_at_enrollment": "Usia Saat Masuk",
    "Displaced": "Mahasiswa Rantau (Displaced)",
    "Debtor": "Memiliki Tunggakan (Debtor)",
    "Tuition_fees_up_to_date": "Status SPP Lancar",
    "Scholarship_holder": "Penerima Beasiswa",
    "Previous_qualification_grade": "Nilai Pendidikan Sebelumnya",
    "Admission_grade": "Nilai Ujian Masuk",
    "Curricular_units_1st_sem_enrolled": "SKS/MK Diambil Sem 1",
    "Curricular_units_1st_sem_evaluations": "Evaluasi Diikuti Sem 1",
    "Curricular_units_1st_sem_approved": "MK Lulus Sem 1",
    "Curricular_units_1st_sem_grade": "Rata-rata Nilai Sem 1",
    "Curricular_units_2nd_sem_enrolled": "SKS/MK Diambil Sem 2",
    "Curricular_units_2nd_sem_evaluations": "Evaluasi Diikuti Sem 2",
    "Curricular_units_2nd_sem_approved": "MK Lulus Sem 2",
    "Curricular_units_2nd_sem_grade": "Rata-rata Nilai Sem 2",
    "PassRate_1st_sem": "Rasio Kelulusan Sem 1",
    "PassRate_2nd_sem": "Rasio Kelulusan Sem 2",
    "Total_approved": "Total MK Lulus (Sem 1+2)",
    "Total_enrolled": "Total MK Diambil (Sem 1+2)",
    "Overall_pass_rate": "Rasio Kelulusan Keseluruhan",
    "Grade_change": "Perubahan Nilai (Sem 2 - Sem 1)",
    "Avg_sem_grade": "Rata-rata Nilai (Sem 1 & 2)",
    "Financial_risk": "Indikator Risiko Finansial",
}


def add_edu_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a new DataFrame copy enriched with academic and financial domain features."""
    return df.assign(
        PassRate_1st_sem=df["Curricular_units_1st_sem_approved"] / (df["Curricular_units_1st_sem_enrolled"] + 1e-5),
        PassRate_2nd_sem=df["Curricular_units_2nd_sem_approved"] / (df["Curricular_units_2nd_sem_enrolled"] + 1e-5),
        Total_approved=df["Curricular_units_1st_sem_approved"] + df["Curricular_units_2nd_sem_approved"],
        Total_enrolled=df["Curricular_units_1st_sem_enrolled"] + df["Curricular_units_2nd_sem_enrolled"],
        Overall_pass_rate=(
            df["Curricular_units_1st_sem_approved"] + df["Curricular_units_2nd_sem_approved"]
        ) / (df["Curricular_units_1st_sem_enrolled"] + df["Curricular_units_2nd_sem_enrolled"] + 1e-5),
        Grade_change=df["Curricular_units_2nd_sem_grade"] - df["Curricular_units_1st_sem_grade"],
        Avg_sem_grade=(df["Curricular_units_1st_sem_grade"] + df["Curricular_units_2nd_sem_grade"]) / 2.0,
        Financial_risk=((df["Tuition_fees_up_to_date"] == 0) | (df["Debtor"] == 1)).astype(int),
    )


def classify_risk_tier(prob: float, medium_threshold: float = 0.46, high_threshold: float = 0.60) -> str:
    """Map dropout probability into High Risk, Medium Risk, or Low Risk."""
    if not 0.0 <= prob <= 1.0:
        raise ValueError(f"Probability must be in [0, 1], got {prob}")
    if prob >= high_threshold:
        return "High Risk"
    if prob >= medium_threshold:
        return "Medium Risk"
    return "Low Risk"


def validate_and_prepare_dataframe(df: pd.DataFrame, raw_features: list[str]) -> pd.DataFrame:
    """Validate required columns and numeric integrity without mutating caller DataFrame."""
    if df.empty:
        raise ValueError("Data input tidak boleh kosong.")
    missing = [c for c in raw_features if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom berikut tidak ditemukan pada data: {missing}")
    clean = df.copy()
    for col in raw_features:
        clean[col] = pd.to_numeric(clean[col], errors="coerce")
    null_cols = clean[raw_features].isna().sum()
    bad_cols = null_cols[null_cols > 0].to_dict()
    if bad_cols:
        raise ValueError(f"Terdapat nilai kosong atau non-numerik pada kolom: {bad_cols}")
    return clean


class _PortablePreprocessor:
    """Version-independent StandardScaler + OneHotEncoder(drop='first') transformer."""

    def __init__(self, weights: dict) -> None:
        self._num_cols: list[str] = list(weights["numeric_features"])
        self._cat_cols: list[str] = list(weights["categorical_features"])
        self._mean = np.asarray(weights["scaler_mean"], dtype=float)
        self._scale = np.asarray(weights["scaler_scale"], dtype=float)
        self._ohe_cats: list[list] = [list(c) for c in weights["ohe_categories"]]
        self._feature_names = np.asarray(weights["feature_names_out"], dtype=object)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform numeric and categorical columns into standardized feature matrix."""
        x_num = (df[self._num_cols].to_numpy(dtype=float) - self._mean) / self._scale
        cat_blocks = []
        for col, cats in zip(self._cat_cols, self._ohe_cats):
            vals = df[col].to_numpy()
            dropped_cats = cats[1:]
            block = np.column_stack([(vals == c).astype(float) for c in dropped_cats])
            cat_blocks.append(block)
        return np.hstack([x_num, *cat_blocks])

    def get_feature_names_out(self) -> np.ndarray:
        """Return output feature names matching ColumnTransformer."""
        return self._feature_names


class _PortableClassifier:
    """Minimal linear classifier container exposing coef_ and intercept_."""

    def __init__(self, weights: dict) -> None:
        self.coef_ = np.asarray([weights["coef"]], dtype=float)
        self.intercept_ = np.asarray([weights["intercept"]], dtype=float)


class PortableLogisticModel:
    """Cross-version fallback LogisticRegression pipeline backed by JSON weights."""

    def __init__(self, weights: dict) -> None:
        pre = _PortablePreprocessor(weights)
        clf = _PortableClassifier(weights)
        self.named_steps = {"pre": pre, "clf": clf}

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Compute binary class probabilities [P(0), P(1)] via logistic sigmoid."""
        x_mat = self.named_steps["pre"].transform(df)
        logits = x_mat @ self.named_steps["clf"].coef_[0] + self.named_steps["clf"].intercept_[0]
        logits = np.clip(logits, -500.0, 500.0)
        p1 = 1.0 / (1.0 + np.exp(-logits))
        return np.column_stack([1.0 - p1, p1])


@st.cache_resource
def load_artifacts(
    model_path: Path = MODEL_PATH,
    metadata_path: Path = METADATA_PATH,
) -> tuple[object, dict]:
    """Load persisted scikit-learn pipeline with version-independent fallback."""
    if not metadata_path.exists():
        raise FileNotFoundError(f"File metadata tidak ditemukan: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    if model_path.exists():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = joblib.load(model_path)
            probe = add_edu_features(pd.DataFrame([PRESET_PROFILES["Risiko Tinggi (Contoh Kasus Dropout)"]])[list(metadata["raw_features"])])
            _ = model.predict_proba(probe)
            return model, metadata
        except Exception:  # noqa: BLE001
            if "portable_weights" in metadata:
                return PortableLogisticModel(metadata["portable_weights"]), metadata
            raise

    if "portable_weights" in metadata:
        return PortableLogisticModel(metadata["portable_weights"]), metadata
    raise FileNotFoundError(f"File model tidak ditemukan: {model_path}")


def score_students(df: pd.DataFrame, model: object, metadata: dict) -> pd.DataFrame:
    """Validate, engineer features, predict dropout probabilities, and assign risk tiers."""
    raw_features = list(metadata["raw_features"])
    threshold = float(metadata["optimal_threshold"])
    validated = validate_and_prepare_dataframe(df, raw_features)
    enriched = add_edu_features(validated[raw_features])
    probs = model.predict_proba(enriched)[:, 1]
    preds = (probs >= threshold).astype(int)
    tiers = [classify_risk_tier(float(p), medium_threshold=threshold, high_threshold=0.60) for p in probs]
    return validated.assign(
        CourseName=validated["Course"].map(COURSE_MAP).fillna(validated["Course"].astype(str)),
        PassRate_Sem1=(enriched["PassRate_1st_sem"] * 100).round(1),
        PassRate_Sem2=(enriched["PassRate_2nd_sem"] * 100).round(1),
        DropoutProbability=np.round(probs, 4),
        PredictedDropout=preds,
        RiskTier=tiers,
    )


def compute_local_contributions(single_df: pd.DataFrame, model: object, raw_features: list[str]) -> pd.DataFrame:
    """Compute top linear log-odds contributions for an individual student prediction."""
    enriched = add_edu_features(single_df[raw_features])
    pre = model.named_steps["pre"]
    clf = model.named_steps["clf"]
    transformed = pre.transform(enriched)[0]
    raw_names = pre.get_feature_names_out()
    coefs = clf.coef_[0]
    contribs = transformed * coefs

    rows = []
    for name, val in zip(raw_names, contribs):
        clean_name = name.replace("num__", "").replace("cat__", "")
        if clean_name.startswith("Course_"):
            code = int(clean_name.removeprefix("Course_"))
            display_name = f"Prodi: {COURSE_MAP.get(code, code)}"
        elif clean_name.startswith("Marital_status_"):
            code = int(clean_name.removeprefix("Marital_status_"))
            display_name = f"Status: {MARITAL_MAP.get(code, code)}"
        else:
            display_name = FEATURE_LABELS.get(clean_name, clean_name)
        rows.append({"Faktor": display_name, "Kontribusi": float(val)})

    contrib_df = pd.DataFrame(rows)
    non_zero = contrib_df[contrib_df["Kontribusi"].abs() > 0.02].copy()
    non_zero["Abs"] = non_zero["Kontribusi"].abs()
    return non_zero.sort_values("Abs", ascending=False).head(8).drop(columns=["Abs"]).sort_values("Kontribusi")


def generate_advisor_recommendations(row: dict[str, int | float], tier: str) -> list[str]:
    """Generate personalized retention recommendations based on student flags and risk tier."""
    recs: list[str] = []
    if row["Tuition_fees_up_to_date"] == 0 or row["Debtor"] == 1:
        recs.append("Prioritaskan konseling keuangan, skema cicilan SPP, atau pengajuan keringanan tunggakan bersama bagian administrasi.")
    if row["Scholarship_holder"] == 0 and tier in ("High Risk", "Medium Risk"):
        recs.append("Evaluasi kelayakan mahasiswa untuk program beasiswa internal atau bantuan biaya kuliah.")
    if row["Curricular_units_1st_sem_approved"] <= 2 or row["Curricular_units_2nd_sem_approved"] <= 2:
        recs.append("Jadwalkan bimbingan akademik intensif dan kelas tutorial remedial karena jumlah mata kuliah lulus masih kritis (<= 2 MK).")
    if row["Curricular_units_2nd_sem_grade"] < row["Curricular_units_1st_sem_grade"] - 1.5:
        recs.append("Lakukan evaluasi penurunan nilai antar-semester bersama dosen wali untuk mengidentifikasi hambatan belajar.")
    if row["Daytime_evening_attendance"] == 0:
        recs.append("Pertimbangkan fleksibilitas jadwal konsultasi malam atau materi asinkron bagi mahasiswa kelas malam.")
    if not recs:
        recs.append("Pertahankan pendampingan rutin tiap semester dan dorong partisipasi kegiatan akademik atau proyek riset.")
    return recs


@st.cache_data(ttl=3600)
def load_enrolled_from_github() -> pd.DataFrame:
    """Fetch official dataset from GitHub and return active Enrolled students."""
    df = pd.read_csv(DEFAULT_DATA_URL, sep=";")
    return df[df["Status"] == "Enrolled"].copy().reset_index(drop=True)


def _apply_preset(preset_name: str) -> None:
    """Copy preset values into session_state keys cleanly."""
    for k, v in PRESET_PROFILES[preset_name].items():
        st.session_state[f"inp_{k}"] = v


def _init_session_defaults() -> None:
    """Ensure initial widget state exists in session_state."""
    if "inp_Course" not in st.session_state:
        _apply_preset("Risiko Tinggi (Contoh Kasus Dropout)")


def _render_individual_tab(model: object, metadata: dict) -> None:
    """Render Tab 1: Individual Student Dropout Simulator."""
    _init_session_defaults()
    st.subheader("Simulasi Risiko Dropout Mahasiswa Individu")
    st.caption("Pilih profil contoh cepat atau sesuaikan data akademik serta finansial mahasiswa di bawah ini.")

    p_cols = st.columns(3)
    for col, preset_name in zip(p_cols, PRESET_PROFILES.keys()):
        if col.button(preset_name, use_container_width=True):
            _apply_preset(preset_name)
            st.rerun()

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**1. Profil & Program Studi**")
        course = st.selectbox(
            "Program Studi",
            options=list(COURSE_MAP.keys()),
            format_func=lambda c: COURSE_MAP[c],
            key="inp_Course",
        )
        attendance = st.selectbox(
            "Jadwal Kuliah",
            options=[1, 0],
            format_func=lambda v: "Kelas Pagi/Siang" if v == 1 else "Kelas Malam",
            key="inp_Daytime_evening_attendance",
        )
        marital = st.selectbox(
            "Status Pernikahan",
            options=list(MARITAL_MAP.keys()),
            format_func=lambda m: MARITAL_MAP[m],
            key="inp_Marital_status",
        )
        gender = st.selectbox(
            "Jenis Kelamin",
            options=[1, 0],
            format_func=lambda g: "Laki-laki" if g == 1 else "Perempuan",
            key="inp_Gender",
        )
        age = st.number_input("Usia Saat Masuk (Tahun)", min_value=17, max_value=70, step=1, key="inp_Age_at_enrollment")
        prev_grade = st.slider("Nilai Pendidikan Sebelumnya", 95.0, 190.0, step=0.5, key="inp_Previous_qualification_grade")
        adm_grade = st.slider("Nilai Ujian Masuk", 95.0, 190.0, step=0.5, key="inp_Admission_grade")

    with col2:
        st.markdown("**2. Status Finansial & Beasiswa**")
        tuition_ok = st.selectbox(
            "Status Pembayaran SPP",
            options=[1, 0],
            format_func=lambda v: "Lancar / Tepat Waktu" if v == 1 else "Menunggak SPP",
            key="inp_Tuition_fees_up_to_date",
        )
        debtor = st.selectbox(
            "Memiliki Tunggakan (Debtor)",
            options=[0, 1],
            format_func=lambda v: "Tidak" if v == 0 else "Ya, Ada Tunggakan",
            key="inp_Debtor",
        )
        scholarship = st.selectbox(
            "Penerima Beasiswa",
            options=[1, 0],
            format_func=lambda v: "Ya, Penerima Beasiswa" if v == 1 else "Bukan Penerima",
            key="inp_Scholarship_holder",
        )
        displaced = st.selectbox(
            "Mahasiswa Rantau (Displaced)",
            options=[1, 0],
            format_func=lambda v: "Ya" if v == 1 else "Tidak",
            key="inp_Displaced",
        )

    with col3:
        st.markdown("**3. Performa Akademik Semester 1 & 2**")
        s1_enr = st.number_input("MK Diambil Sem 1", min_value=0, max_value=26, step=1, key="inp_Curricular_units_1st_sem_enrolled")
        s1_eval = st.number_input("Evaluasi Diikuti Sem 1", min_value=0, max_value=45, step=1, key="inp_Curricular_units_1st_sem_evaluations")
        s1_app = st.number_input("MK Lulus Sem 1", min_value=0, max_value=26, step=1, key="inp_Curricular_units_1st_sem_approved")
        s1_grd = st.number_input("Rata-rata Nilai Sem 1 (0-20)", min_value=0.0, max_value=20.0, step=0.1, key="inp_Curricular_units_1st_sem_grade")
        s2_enr = st.number_input("MK Diambil Sem 2", min_value=0, max_value=23, step=1, key="inp_Curricular_units_2nd_sem_enrolled")
        s2_eval = st.number_input("Evaluasi Diikuti Sem 2", min_value=0, max_value=33, step=1, key="inp_Curricular_units_2nd_sem_evaluations")
        s2_app = st.number_input("MK Lulus Sem 2", min_value=0, max_value=20, step=1, key="inp_Curricular_units_2nd_sem_approved")
        s2_grd = st.number_input("Rata-rata Nilai Sem 2 (0-20)", min_value=0.0, max_value=20.0, step=0.1, key="inp_Curricular_units_2nd_sem_grade")

    student_dict: dict[str, int | float] = {
        "Course": int(course),
        "Daytime_evening_attendance": int(attendance),
        "Marital_status": int(marital),
        "Gender": int(gender),
        "Age_at_enrollment": int(age),
        "Displaced": int(displaced),
        "Debtor": int(debtor),
        "Tuition_fees_up_to_date": int(tuition_ok),
        "Scholarship_holder": int(scholarship),
        "Previous_qualification_grade": float(prev_grade),
        "Admission_grade": float(adm_grade),
        "Curricular_units_1st_sem_enrolled": int(s1_enr),
        "Curricular_units_1st_sem_evaluations": int(s1_eval),
        "Curricular_units_1st_sem_approved": int(s1_app),
        "Curricular_units_1st_sem_grade": float(s1_grd),
        "Curricular_units_2nd_sem_enrolled": int(s2_enr),
        "Curricular_units_2nd_sem_evaluations": int(s2_eval),
        "Curricular_units_2nd_sem_approved": int(s2_app),
        "Curricular_units_2nd_sem_grade": float(s2_grd),
    }

    scored = score_students(pd.DataFrame([student_dict]), model, metadata)
    prob = float(scored["DropoutProbability"].iloc[0])
    tier = str(scored["RiskTier"].iloc[0])
    pr1 = float(scored["PassRate_Sem1"].iloc[0])
    pr2 = float(scored["PassRate_Sem2"].iloc[0])

    st.divider()
    res_left, res_right = st.columns([1.0, 1.35])
    with res_left:
        gauge_color = "#D64545" if tier == "High Risk" else ("#E69F00" if tier == "Medium Risk" else "#2C4C6B")
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                number={"suffix": "%", "valueformat": ".1f"},
                title={"text": f"Probabilitas Dropout ({tier})"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": gauge_color},
                    "steps": [
                        {"range": [0, 46], "color": "#E2E8F0"},
                        {"range": [46, 60], "color": "#FEF3C7"},
                        {"range": [60, 100], "color": "#FEE2E2"},
                    ],
                    "threshold": {"line": {"color": "#1F2937", "width": 3}, "thickness": 0.75, "value": float(metadata["optimal_threshold"]) * 100},
                },
            )
        )
        fig_gauge.update_layout(height=280, margin=dict(l=20, r=20, t=50, b=10))
        st.plotly_chart(fig_gauge, use_container_width=True)

        m1, m2, m3 = st.columns(3)
        m1.metric("Kategori Risiko", tier)
        m2.metric("Kelulusan Sem 1", f"{pr1:.1f}%")
        m3.metric("Kelulusan Sem 2", f"{pr2:.1f}%")

    with res_right:
        contrib_df = compute_local_contributions(pd.DataFrame([student_dict]), model, list(metadata["raw_features"]))
        contrib_df["Arah"] = np.where(contrib_df["Kontribusi"] >= 0, "Menaikkan Risiko", "Menahan Risiko")
        fig_c = px.bar(
            contrib_df,
            x="Kontribusi",
            y="Faktor",
            color="Arah",
            orientation="h",
            color_discrete_map={"Menaikkan Risiko": "#D64545", "Menahan Risiko": "#2C4C6B"},
            title="Faktor Utama yang Memengaruhi Prediksi Mahasiswa Ini",
        )
        fig_c.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10), showlegend=True, yaxis_title="")
        st.plotly_chart(fig_c, use_container_width=True)

    st.markdown("**Rekomendasi Tindak Lanjut untuk Penasihat Akademik:**")
    for rec in generate_advisor_recommendations(student_dict, tier):
        st.markdown(f"- {rec}")


def _render_batch_tab(model: object, metadata: dict) -> None:
    """Render Tab 2: Early Warning Batch Scoring."""
    st.subheader("Daftar Prioritas Early Warning Mahasiswa Aktif (Batch Scoring)")
    st.caption("Nilai seluruh 794 mahasiswa berstatus Enrolled dari dataset Jaya Jaya Institut atau unggah file CSV baru.")

    source_mode = st.radio(
        "Sumber Data Mahasiswa",
        options=["Gunakan 794 Mahasiswa Aktif (Enrolled) Jaya Jaya Institut", "Unggah File CSV Sendiri"],
        horizontal=True,
    )

    input_df: pd.DataFrame | None = None
    if source_mode == "Gunakan 794 Mahasiswa Aktif (Enrolled) Jaya Jaya Institut":
        try:
            input_df = load_enrolled_from_github()
        except Exception as exc:  # noqa: BLE001
            st.error(f"Gagal mengunduh dataset dari GitHub: {exc}")
            return
    else:
        uploaded = st.file_uploader("Unggah file CSV (pemisah koma `,` atau titik koma `;`)", type=["csv"])
        if uploaded is not None:
            try:
                sample_line = uploaded.getvalue().decode("utf-8", errors="ignore").splitlines()[0]
                sep = ";" if sample_line.count(";") > sample_line.count(",") else ","
                input_df = pd.read_csv(uploaded, sep=sep)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Gagal membaca file CSV: {exc}")
                return

    if input_df is None:
        st.info("Silakan pilih sumber data atau unggah file CSV untuk memulai penilaian risiko batch.")
        return

    try:
        scored_df = score_students(input_df, model, metadata)
    except ValueError as exc:
        st.error(f"Validasi input gagal: {exc}")
        return

    high_cnt = int((scored_df["RiskTier"] == "High Risk").sum())
    med_cnt = int((scored_df["RiskTier"] == "Medium Risk").sum())
    low_cnt = int((scored_df["RiskTier"] == "Low Risk").sum())

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Mahasiswa Dinilai", f"{len(scored_df):,}")
    k2.metric("High Risk (>= 60%)", f"{high_cnt:,}")
    k3.metric("Medium Risk (46% - 59%)", f"{med_cnt:,}")
    k4.metric("Low Risk (< 46%)", f"{low_cnt:,}")

    tier_counts = (
        scored_df["RiskTier"]
        .value_counts()
        .reindex(["High Risk", "Medium Risk", "Low Risk"])
        .fillna(0)
        .reset_index()
    )
    tier_counts.columns = ["RiskTier", "Jumlah"]
    fig_tier = px.bar(
        tier_counts,
        x="Jumlah",
        y="RiskTier",
        orientation="h",
        color="RiskTier",
        text="Jumlah",
        color_discrete_map={"High Risk": "#D64545", "Medium Risk": "#E69F00", "Low Risk": "#94A3B8"},
        title="Distribusi Kategori Risiko Dropout",
    )
    fig_tier.update_layout(height=250, showlegend=False, yaxis={"categoryorder": "array", "categoryarray": ["Low Risk", "Medium Risk", "High Risk"]})
    st.plotly_chart(fig_tier, use_container_width=True)

    f1, f2 = st.columns(2)
    selected_tiers = f1.multiselect("Filter Kategori Risiko", ["High Risk", "Medium Risk", "Low Risk"], default=["High Risk", "Medium Risk"])
    selected_courses = f2.multiselect("Filter Program Studi", sorted(scored_df["CourseName"].unique().tolist()))

    filtered = scored_df[scored_df["RiskTier"].isin(selected_tiers)] if selected_tiers else scored_df
    if selected_courses:
        filtered = filtered[filtered["CourseName"].isin(selected_courses)]

    display_cols = [
        "CourseName",
        "Tuition_fees_up_to_date",
        "Debtor",
        "Scholarship_holder",
        "Curricular_units_1st_sem_approved",
        "Curricular_units_2nd_sem_approved",
        "PassRate_Sem1",
        "PassRate_Sem2",
        "DropoutProbability",
        "RiskTier",
    ]
    sorted_view = filtered.sort_values("DropoutProbability", ascending=False)
    st.dataframe(sorted_view[display_cols], use_container_width=True, height=340)

    csv_bytes = sorted_view.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Unduh Hasil Prediksi (CSV)",
        data=csv_bytes,
        file_name="jaya_jaya_institut_risk_predictions.csv",
        mime="text/csv",
    )


def _render_about_tab(metadata: dict) -> None:
    """Render Tab 3: Model Performance & Advisor Guide."""
    st.subheader("Performa Model & Panduan Penggunaan")
    metrics = metadata["holdout_metrics"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy (Holdout)", f"{metrics['accuracy']*100:.2f}%")
    c2.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")
    c3.metric("PR-AUC", f"{metrics['pr_auc']:.4f}")
    c4.metric("Recall (Dropout)", f"{metrics['recall']*100:.2f}%")

    st.markdown(
        f"""
        **Spesifikasi Model:**
        - **Algoritma:** `LogisticRegression` (L2, `C={metadata['best_params']['clf__C']}`) dengan *StandardScaler* dan *OneHotEncoder*.
        - **Threshold Klasifikasi Optimal:** `{metadata['optimal_threshold']}` (ditentukan via *Out-of-Fold* pada data latih tanpa kebocoran data uji).
        - **Kategori Risiko:**
          - **High Risk:** Probabilitas >= `0.60` (intervensi konseling akademik & finansial segera)
          - **Medium Risk:** Probabilitas `{metadata['optimal_threshold']} - 0.59` (pemantauan dosen wali & tutorial)
          - **Low Risk:** Probabilitas < `{metadata['optimal_threshold']}` (pembinaan reguler)
        - **Cara Penggunaan oleh Penasihat Akademik:** Gunakan tab **Prediksi Individu** saat sesi konsultasi mahasiswa untuk simulasi skenario (misalnya dampak pelunasan SPP atau penambahan mata kuliah lulus), dan gunakan tab **Early Warning Batch** setiap akhir semester untuk memprioritaskan 794 mahasiswa aktif berstatus *Enrolled*.
        """
    )


def main() -> None:
    """Run Streamlit application."""
    st.set_page_config(
        page_title="Jaya Jaya Institut: Early Warning Dropout",
        page_icon="🎓",
        layout="wide",
    )
    st.title("Jaya Jaya Institut: Sistem Deteksi Dini Risiko Dropout Mahasiswa")
    st.markdown(
        "Prototype pendukung keputusan akademik berbasis Machine Learning untuk memprediksi risiko *dropout* dan memandu intervensi tepat sasaran."
    )

    model, metadata = load_artifacts()
    tab1, tab2, tab3 = st.tabs(["Prediksi Individu", "Early Warning Batch (794 Enrolled)", "Ringkasan Model & Panduan"])

    with tab1:
        _render_individual_tab(model, metadata)
    with tab2:
        _render_batch_tab(model, metadata)
    with tab3:
        _render_about_tab(metadata)


if __name__ == "__main__":
    main()
