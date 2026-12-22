"""
ML-Based Student Performance Prediction System
----------------------------------------------
Streamlit web application providing:
1. Executive Dashboard with KPI cards and Matplotlib/Seaborn visualizations
2. Student Input Form & Real-Time ML Marks Prediction with personalized advice
3. Model Evaluation page (MAE, MSE, RMSE, R2, Baseline, Residuals, Coefficients)
4. Dataset & Project Documentation overview

All paths are relative to this file so the project works on any computer.
Note: `student_performance.csv` contains synthetic sample data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score

from train_model import (
    FEATURE_COLUMNS,
    RANDOM_STATE,
    TARGET_COLUMN,
    build_pipeline,
    categorize_performance,
    split_dataset,
)

# ---------------------------------------------------------------------------
# Page Configuration & Paths
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Student Performance Prediction System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "student_performance.csv"
MODEL_PATH = BASE_DIR / "student_model.pkl"

CATEGORY_ORDER = ["Excellent", "Good", "Average", "Poor"]
CATEGORY_COLORS = {
    "Excellent": "#059669",
    "Good": "#2563EB",
    "Average": "#D97706",
    "Poor": "#DC2626",
}
CATEGORY_BG = {
    "Excellent": "#ECFDF5",
    "Good": "#EFF6FF",
    "Average": "#FFFBEB",
    "Poor": "#FEF2F2",
}
CATEGORY_RANGES = {
    "Excellent": "80 – 100",
    "Good": "60 – 79",
    "Average": "40 – 59",
    "Poor": "Below 40",
}

# Configure global Matplotlib / Seaborn theme
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update(
    {
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": "#CBD5E1",
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.8,
        "font.family": "sans-serif",
        "text.color": "#0F2942",
        "axes.labelcolor": "#334155",
        "xtick.color": "#475569",
        "ytick.color": "#475569",
    }
)

# ---------------------------------------------------------------------------
# Custom CSS — Modern Light Blue & White Theme
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
    /* Global background and spacing */
    .stApp {
        background: linear-gradient(180deg, #F4F7FC 0%, #EEF4FB 100%);
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0F2942 0%, #163A5F 100%);
        color: #FFFFFF;
    }
    section[data-testid="stSidebar"] * {
        color: #F8FAFC !important;
    }
    section[data-testid="stSidebar"] .stRadio label {
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 10px;
        padding: 0.55rem 0.85rem;
        margin-bottom: 0.45rem;
        width: 100%;
        transition: all 0.2s ease;
    }
    section[data-testid="stSidebar"] .stRadio label:hover {
        background: rgba(59, 130, 246, 0.35);
        border-color: rgba(147, 197, 253, 0.6);
    }

    /* Hero banner */
    .hero-banner {
        background: linear-gradient(125deg, #1E3A8A 0%, #2563EB 60%, #3B82F6 100%);
        color: #FFFFFF;
        padding: 1.6rem 2rem;
        border-radius: 16px;
        box-shadow: 0 10px 25px rgba(37, 99, 235, 0.18);
        margin-bottom: 1.4rem;
    }
    .hero-banner h1 {
        color: #FFFFFF !important;
        font-size: 1.85rem;
        font-weight: 700;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.02em;
    }
    .hero-banner p {
        color: #DBEAFE !important;
        font-size: 0.98rem;
        margin: 0;
    }

    /* KPI cards */
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 4px solid #2563EB;
        border-radius: 14px;
        padding: 1.15rem 1.25rem;
        box-shadow: 0 4px 14px rgba(15, 41, 66, 0.05);
        height: 100%;
    }
    .kpi-card.green { border-top-color: #059669; }
    .kpi-card.amber { border-top-color: #D97706; }
    .kpi-card.indigo { border-top-color: #4F46E5; }
    .kpi-label {
        font-size: 0.82rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748B;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.9rem;
        font-weight: 700;
        color: #0F2942;
        line-height: 1.15;
    }
    .kpi-sub {
        font-size: 0.82rem;
        color: #64748B;
        margin-top: 0.35rem;
    }

    /* Chart / content cards (native Streamlit bordered containers) */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: #FFFFFF;
        border: 1px solid #E2E8F0 !important;
        border-radius: 14px !important;
        padding: 0.9rem 1.05rem 0.6rem 1.05rem !important;
        box-shadow: 0 4px 14px rgba(15, 41, 66, 0.04);
        margin-bottom: 0.7rem;
    }
    .section-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #0F2942;
        margin: 0 0 0.15rem 0;
    }
    .section-subtitle {
        font-size: 0.85rem;
        color: #64748B;
        margin: 0 0 0.55rem 0;
    }

    /* Sidebar brand badge */
    .sidebar-brand {
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.14);
        border-radius: 12px;
        padding: 0.9rem 1rem;
        margin-bottom: 1rem;
    }
    .sidebar-brand h2 {
        font-size: 1.05rem;
        font-weight: 700;
        margin: 0;
        color: #FFFFFF !important;
        line-height: 1.3;
    }
    .sidebar-brand p {
        font-size: 0.78rem;
        margin: 0.25rem 0 0 0;
        color: #BFDBFE !important;
    }
    .sidebar-meta {
        background: rgba(255, 255, 255, 0.07);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 12px;
        padding: 0.85rem 0.95rem;
        font-size: 0.8rem;
        line-height: 1.55;
        margin-top: 1rem;
    }

    /* Prediction Result Card */
    .result-hero {
        background: #FFFFFF;
        border: 1px solid #DBEAFE;
        border-radius: 16px;
        padding: 1.5rem 1.8rem;
        box-shadow: 0 8px 24px rgba(37, 99, 235, 0.09);
        margin-bottom: 1rem;
    }
    .result-score {
        font-size: 2.8rem;
        font-weight: 800;
        color: #1D4ED8;
        line-height: 1.05;
    }
    .category-pill {
        display: inline-block;
        padding: 0.35rem 0.95rem;
        border-radius: 999px;
        font-size: 0.9rem;
        font-weight: 700;
        letter-spacing: 0.02em;
    }
    .suggestion-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #2563EB;
        border-radius: 10px;
        padding: 0.8rem 1rem;
        margin-bottom: 0.6rem;
        font-size: 0.92rem;
        color: #1E293B;
    }
    .suggestion-card.high { border-left-color: #DC2626; background: #FEF2F2; }
    .suggestion-card.good { border-left-color: #059669; background: #ECFDF5; }

    /* Styled form submit button */
    div.stFormSubmitButton > button {
        background: linear-gradient(90deg, #1D4ED8 0%, #2563EB 100%);
        color: #FFFFFF;
        border: none;
        border-radius: 10px;
        font-weight: 600;
        font-size: 1rem;
        padding: 0.65rem 1.4rem;
        width: 100%;
        box-shadow: 0 4px 12px rgba(29, 78, 216, 0.25);
    }
    div.stFormSubmitButton > button:hover {
        background: linear-gradient(90deg, #1E40AF 0%, #1D4ED8 100%);
        color: #FFFFFF;
    }

    /* Footer note */
    .footer-note {
        text-align: center;
        color: #64748B;
        font-size: 0.8rem;
        margin-top: 2rem;
        padding-top: 1rem;
        border-top: 1px solid #E2E8F0;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached Loaders & Helpers
# ---------------------------------------------------------------------------
@st.cache_data
def load_dataset(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str)


@st.cache_resource
def load_model(path_str: str) -> Any:
    return joblib.load(path_str)


@st.cache_data
def evaluate_model_on_split(_model: Any, df: pd.DataFrame) -> dict[str, Any]:
    """Compute held-out test metrics, baseline metrics, CV scores, and coefficients."""
    X_train, X_test, y_train, y_test = split_dataset(df)

    y_train_pred = np.clip(_model.predict(X_train), 0.0, 100.0)
    y_test_pred = np.clip(_model.predict(X_test), 0.0, 100.0)

    baseline = DummyRegressor(strategy="mean")
    baseline.fit(X_train, y_train)
    y_base_pred = baseline.predict(X_test)

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_r2 = cross_val_score(build_pipeline(), X_train, y_train, cv=cv, scoring="r2")
    cv_rmse = -cross_val_score(
        build_pipeline(), X_train, y_train, cv=cv, scoring="neg_root_mean_squared_error"
    )

    preprocessor = _model.named_steps["preprocessor"]
    regressor = _model.named_steps["regressor"]
    raw_names = preprocessor.get_feature_names_out()
    clean_names = [
        name.replace("num__", "")
        .replace("cat__", "")
        .replace("_", " ")
        .title()
        for name in raw_names
    ]
    coef_df = (
        pd.DataFrame({"Feature": clean_names, "Coefficient": regressor.coef_})
        .sort_values(by="Coefficient", key=np.abs, ascending=True)
        .reset_index(drop=True)
    )

    def _metrics(yt: pd.Series, yp: np.ndarray) -> dict[str, float]:
        mse = float(mean_squared_error(yt, yp))
        return {
            "MAE": float(mean_absolute_error(yt, yp)),
            "MSE": mse,
            "RMSE": float(np.sqrt(mse)),
            "R2": float(r2_score(yt, yp)),
        }

    return {
        "train_size": len(X_train),
        "test_size": len(X_test),
        "train_metrics": _metrics(y_train, y_train_pred),
        "test_metrics": _metrics(y_test, y_test_pred),
        "baseline_metrics": _metrics(y_test, y_base_pred),
        "cv_r2_mean": float(cv_r2.mean()),
        "cv_r2_std": float(cv_r2.std()),
        "cv_rmse_mean": float(cv_rmse.mean()),
        "cv_rmse_std": float(cv_rmse.std()),
        "y_test": y_test.to_numpy(),
        "y_test_pred": y_test_pred,
        "residuals": y_test.to_numpy() - y_test_pred,
        "coef_df": coef_df,
    }


def generate_study_suggestions(inputs: dict[str, Any], predicted_marks: float) -> list[tuple[str, str]]:
    """
    Generate personalized, actionable study suggestions from student inputs.
    Returns list of (priority_class, message) tuples.
    """
    tips: list[tuple[str, str]] = []

    study_hours = inputs["study_hours_per_day"]
    attendance = inputs["attendance_percentage"]
    prev_marks = inputs["previous_exam_marks"]
    assignments = inputs["assignment_completion_percentage"]
    sleep = inputs["sleep_hours"]
    internet = inputs["internet_access"]
    extra = inputs["extracurricular_activities"]

    if study_hours < 3.0:
        tips.append(
            (
                "high",
                f"<strong>Increase Daily Study Time:</strong> You currently study {study_hours:.1f} hrs/day. "
                "Gradually build up to 4.5–6 focused hours using 45-minute Pomodoro sessions.",
            )
        )
    elif study_hours < 5.0:
        tips.append(
            (
                "normal",
                f"<strong>Add Structured Revision:</strong> At {study_hours:.1f} hrs/day, adding 1 extra hour "
                "of active recall and past-paper practice can noticeably boost your final marks.",
            )
        )
    else:
        tips.append(
            (
                "good",
                f"<strong>Strong Study Routine:</strong> Studying {study_hours:.1f} hrs/day is a great habit. "
                "Prioritize concept clarity, mock tests, and timed problem-solving over passive rereading.",
            )
        )

    if attendance < 75:
        tips.append(
            (
                "high",
                f"<strong>Improve Attendance ({attendance:.0f}%):</strong> Falling below 75% hurts both "
                "understanding and eligibility. Aim to attend every lecture and review missed notes weekly.",
            )
        )
    elif attendance < 85:
        tips.append(
            (
                "normal",
                f"<strong>Boost Classroom Consistency ({attendance:.0f}%):</strong> Pushing attendance above 85% "
                "helps you catch instructor hints and clarify doubts directly in class.",
            )
        )

    if assignments < 70:
        tips.append(
            (
                "high",
                f"<strong>Complete Pending Assignments ({assignments:.0f}%):</strong> Unfinished coursework "
                "leads to lost internal marks and weak exam prep. Create a weekly deadline checklist.",
            )
        )
    elif assignments < 90:
        tips.append(
            (
                "normal",
                f"<strong>Target 90%+ Assignment Completion ({assignments:.0f}%):</strong> Finishing the remaining "
                "tasks on time strengthens practical understanding and secures internal grades.",
            )
        )

    if prev_marks < 55:
        tips.append(
            (
                "high",
                f"<strong>Strengthen Core Fundamentals:</strong> Previous marks ({prev_marks:.0f}/100) suggest "
                "gaps in foundational topics. Revisit basics, form a study group, and practice solved examples.",
            )
        )
    elif prev_marks < 75:
        tips.append(
            (
                "normal",
                f"<strong>Analyze Past Exam Mistakes:</strong> Review papers where you scored {prev_marks:.0f}/100 "
                "to spot recurring weak chapters and allocate extra revision time to them.",
            )
        )

    if sleep < 6.0:
        tips.append(
            (
                "high",
                f"<strong>Prioritize Sleep ({sleep:.1f} hrs):</strong> Less than 6 hours weakens memory retention "
                "and exam focus. Aim for a consistent 7–8 hours every night.",
            )
        )
    elif sleep > 9.0:
        tips.append(
            (
                "normal",
                f"<strong>Balance Your Schedule ({sleep:.1f} hrs sleep):</strong> Try tightening sleep to 7–8.5 hours "
                "so you keep energy high while gaining extra productive daytime hours.",
            )
        )

    if internet == "No":
        tips.append(
            (
                "normal",
                "<strong>Leverage Offline Learning Resources:</strong> Without home internet, use the college library, "
                "downloaded PDF textbooks, and offline video lectures cached during campus hours.",
            )
        )

    if extra == "No":
        tips.append(
            (
                "normal",
                "<strong>Consider Balanced Extracurriculars:</strong> Light participation in technical clubs or sports "
                "reduces stress, builds confidence, and improves time management.",
            )
        )

    if predicted_marks >= 80:
        tips.append(
            (
                "good",
                "<strong>Stretch Goal for Top Honors:</strong> You are on track for an <em>Excellent</em> score. "
                "Mentor peers, attempt challenging application questions, and maintain steady revision before finals.",
            )
        )

    return tips


def render_kpi_card(label: str, value: str, subtitle: str, variant: str = "") -> str:
    cls = f"kpi-card {variant}".strip()
    return (
        f'<div class="{cls}">'
        f'  <div class="kpi-label">{label}</div>'
        f'  <div class="kpi-value">{value}</div>'
        f'  <div class="kpi-sub">{subtitle}</div>'
        f"</div>"
    )


def render_hero(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="hero-banner"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Artifact Check
# ---------------------------------------------------------------------------
if not DATA_PATH.exists() or not MODEL_PATH.exists():
    render_hero(
        "Student Performance Prediction System",
        "Setup required before launching the dashboard.",
    )
    st.error(
        "Missing required project files (`student_performance.csv` or `student_model.pkl`). "
        "Please run `python train_model.py` in your project folder, then refresh this page."
    )
    st.stop()

df = load_dataset(str(DATA_PATH))
model = load_model(str(MODEL_PATH))

# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <h2>🎓 Student Performance<br/>Prediction System</h2>
            <p>ML-Based Academic Analytics</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigation",
        options=["Dashboard", "Predict Marks", "Model Evaluation", "About & Dataset"],
        index=0,
        label_visibility="collapsed",
    )

    st.markdown(
        f"""
        <div class="sidebar-meta">
            <strong>Model:</strong> Linear Regression<br/>
            <strong>Records:</strong> {len(df)} students (synthetic)<br/>
            <strong>Features:</strong> {len(FEATURE_COLUMNS)} academic &amp; lifestyle<br/>
            <strong>Split:</strong> 80% Train / 20% Test<br/>
            <strong>Library:</strong> Scikit-learn + Joblib
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# PAGE 1: DASHBOARD
# ---------------------------------------------------------------------------
if page == "Dashboard":
    render_hero(
        "Student Performance Prediction System",
        "Interactive analytics dashboard summarizing student exam marks, study habits, and key performance trends.",
    )

    # KPI Row
    total_students = len(df)
    avg_marks = df[TARGET_COLUMN].mean()
    highest_marks = df[TARGET_COLUMN].max()
    lowest_marks = df[TARGET_COLUMN].min()
    excellent_pct = (df["performance_category"] == "Excellent").mean() * 100

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            render_kpi_card(
                "Total Students",
                f"{total_students:,}",
                "Synthetic sample records",
            ),
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            render_kpi_card(
                "Average Marks",
                f"{avg_marks:.1f}",
                f"Median: {df[TARGET_COLUMN].median():.1f} / 100",
                "indigo",
            ),
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            render_kpi_card(
                "Highest Marks",
                f"{highest_marks:.1f}",
                f"{excellent_pct:.1f}% in Excellent tier",
                "green",
            ),
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            render_kpi_card(
                "Lowest Marks",
                f"{lowest_marks:.1f}",
                f"Std Dev: {df[TARGET_COLUMN].std():.1f} marks",
                "amber",
            ),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    # Row 1 Charts: Distribution + Category Breakdown
    col_left, col_right = st.columns([1.25, 1])

    with col_left:
        with st.container(border=True):
            st.markdown(
                '<div class="section-title">Student Performance Distribution</div>'
                '<div class="section-subtitle">Histogram and density curve of final exam marks (0–100)</div>',
                unsafe_allow_html=True,
            )
            fig1, ax1 = plt.subplots(figsize=(6.8, 3.8), dpi=130)
            sns.histplot(
                data=df,
                x=TARGET_COLUMN,
                bins=22,
                kde=True,
                color="#2563EB",
                alpha=0.55,
                edgecolor="#FFFFFF",
                linewidth=0.7,
                ax=ax1,
            )
            ax1.axvline(
                avg_marks,
                color="#DC2626",
                linestyle="--",
                linewidth=1.6,
                label=f"Mean ({avg_marks:.1f})",
            )
            ax1.axvline(
                df[TARGET_COLUMN].median(),
                color="#059669",
                linestyle=":",
                linewidth=1.8,
                label=f"Median ({df[TARGET_COLUMN].median():.1f})",
            )
            ax1.set_xlabel("Final Exam Marks (out of 100)")
            ax1.set_ylabel("Number of Students")
            ax1.set_xlim(0, 102)
            ax1.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0")
            sns.despine(ax=ax1)
            fig1.tight_layout()
            st.pyplot(fig1, use_container_width=True)
            plt.close(fig1)

    with col_right:
        with st.container(border=True):
            st.markdown(
                '<div class="section-title">Performance Category Breakdown</div>'
                '<div class="section-subtitle">Student count across the four grading tiers</div>',
                unsafe_allow_html=True,
            )
            cat_counts = (
                df["performance_category"]
                .value_counts()
                .reindex(CATEGORY_ORDER, fill_value=0)
            )
            fig2, ax2 = plt.subplots(figsize=(5.5, 3.8), dpi=130)
            palette = [CATEGORY_COLORS[c] for c in CATEGORY_ORDER]
            bars = sns.barplot(
                x=cat_counts.index,
                y=cat_counts.values,
                hue=cat_counts.index,
                palette=palette,
                legend=False,
                ax=ax2,
            )
            max_val = max(cat_counts.values) if len(cat_counts.values) else 1
            ax2.set_ylim(0, max_val * 1.2)
            for bar, count in zip(bars.patches, cat_counts.values):
                pct = (count / total_students) * 100
                ax2.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max_val * 0.025,
                    f"{count}\n({pct:.1f}%)",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="bold",
                    color="#0F2942",
                )
            ax2.set_xlabel("Performance Category")
            ax2.set_ylabel("Number of Students")
            sns.despine(ax=ax2)
            fig2.tight_layout()
            st.pyplot(fig2, use_container_width=True)
            plt.close(fig2)

    # Row 2 Charts: Study Hours vs Marks + Attendance vs Marks
    col_l2, col_r2 = st.columns(2)

    with col_l2:
        with st.container(border=True):
            st.markdown(
                '<div class="section-title">Study Hours vs Exam Marks</div>'
                '<div class="section-subtitle">Strong positive relationship between daily study effort and exam scores</div>',
                unsafe_allow_html=True,
            )
            corr_study = df["study_hours_per_day"].corr(df[TARGET_COLUMN])
            fig3, ax3 = plt.subplots(figsize=(6.4, 3.7), dpi=130)
            sns.scatterplot(
                data=df,
                x="study_hours_per_day",
                y=TARGET_COLUMN,
                hue="performance_category",
                hue_order=CATEGORY_ORDER,
                palette=CATEGORY_COLORS,
                alpha=0.72,
                s=42,
                edgecolor="none",
                ax=ax3,
            )
            sns.regplot(
                data=df,
                x="study_hours_per_day",
                y=TARGET_COLUMN,
                scatter=False,
                color="#0F2942",
                line_kws={"linewidth": 2.0, "linestyle": "--"},
                ax=ax3,
            )
            ax3.set_title(f"Pearson Correlation r = {corr_study:.2f}", fontsize=10, color="#1D4ED8", loc="right")
            ax3.set_xlabel("Study Hours Per Day")
            ax3.set_ylabel("Final Exam Marks")
            ax3.legend(title="Category", fontsize=8, title_fontsize=8.5, frameon=True, loc="lower right")
            sns.despine(ax=ax3)
            fig3.tight_layout()
            st.pyplot(fig3, use_container_width=True)
            plt.close(fig3)

    with col_r2:
        with st.container(border=True):
            st.markdown(
                '<div class="section-title">Attendance vs Exam Marks</div>'
                '<div class="section-subtitle">Higher classroom attendance aligns with stronger final scores</div>',
                unsafe_allow_html=True,
            )
            corr_att = df["attendance_percentage"].corr(df[TARGET_COLUMN])
            fig4, ax4 = plt.subplots(figsize=(6.4, 3.7), dpi=130)
            sns.scatterplot(
                data=df,
                x="attendance_percentage",
                y=TARGET_COLUMN,
                hue="performance_category",
                hue_order=CATEGORY_ORDER,
                palette=CATEGORY_COLORS,
                alpha=0.72,
                s=42,
                edgecolor="none",
                ax=ax4,
            )
            sns.regplot(
                data=df,
                x="attendance_percentage",
                y=TARGET_COLUMN,
                scatter=False,
                color="#0F2942",
                line_kws={"linewidth": 2.0, "linestyle": "--"},
                ax=ax4,
            )
            ax4.set_title(f"Pearson Correlation r = {corr_att:.2f}", fontsize=10, color="#1D4ED8", loc="right")
            ax4.set_xlabel("Attendance Percentage (%)")
            ax4.set_ylabel("Final Exam Marks")
            ax4.legend(title="Category", fontsize=8, title_fontsize=8.5, frameon=True, loc="lower right")
            sns.despine(ax=ax4)
            fig4.tight_layout()
            st.pyplot(fig4, use_container_width=True)
            plt.close(fig4)

    # Interactive Dataset Sample Preview
    with st.expander("Explore Student Dataset Records (Synthetic Sample Data)", expanded=False):
        filter_cat = st.multiselect(
            "Filter by Performance Category",
            options=CATEGORY_ORDER,
            default=CATEGORY_ORDER,
        )
        filtered = df[df["performance_category"].isin(filter_cat)]
        st.caption(f"Showing {len(filtered)} of {len(df)} records")
        st.dataframe(filtered.head(25), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 2: PREDICT MARKS
# ---------------------------------------------------------------------------
elif page == "Predict Marks":
    render_hero(
        "Predict Student Exam Marks",
        "Enter a student's academic and lifestyle details below to predict final marks using the trained Linear Regression model.",
    )

    with st.form("student_prediction_form", border=True):
        st.markdown("#### Student Profile & Academic Inputs")

        r1c1, r1c2, r1c3 = st.columns([2, 1, 1])
        with r1c1:
            student_name = st.text_input(
                "Student Name",
                value="Aarav Sharma",
                placeholder="Enter full name (e.g., Riya Patel)",
            )
        with r1c2:
            age = st.number_input("Student Age", min_value=15, max_value=35, value=20, step=1)
        with r1c3:
            gender = st.selectbox("Gender", options=["Male", "Female", "Other"], index=0)

        st.markdown("<hr style='margin: 0.75rem 0; border-color: #E2E8F0;'/>", unsafe_allow_html=True)
        st.markdown("#### Study & Performance Metrics")

        r2c1, r2c2 = st.columns(2)
        with r2c1:
            study_hours = st.slider(
                "Study Hours Per Day",
                min_value=0.0,
                max_value=12.0,
                value=5.5,
                step=0.5,
            )
            previous_marks = st.slider(
                "Previous Exam Marks (out of 100)",
                min_value=0,
                max_value=100,
                value=72,
                step=1,
            )
            sleep_hours = st.slider(
                "Sleep Hours Per Night",
                min_value=3.0,
                max_value=12.0,
                value=7.0,
                step=0.5,
            )

        with r2c2:
            attendance = st.slider(
                "Attendance Percentage (%)",
                min_value=0,
                max_value=100,
                value=85,
                step=1,
            )
            assignment_completion = st.slider(
                "Assignment Completion Percentage (%)",
                min_value=0,
                max_value=100,
                value=82,
                step=1,
            )
            r2_sub1, r2_sub2 = st.columns(2)
            with r2_sub1:
                internet_access = st.selectbox("Internet Access", options=["Yes", "No"], index=0)
            with r2_sub2:
                extracurricular = st.selectbox(
                    "Extracurricular Activities", options=["Yes", "No"], index=0
                )

        st.markdown("<div style='height: 0.4rem;'></div>", unsafe_allow_html=True)
        submitted = st.form_submit_button("Predict Final Exam Marks", use_container_width=True)

    if submitted:
        cleaned_name = student_name.strip()
        if not cleaned_name:
            st.warning("Please enter the Student Name before predicting.")
        else:
            input_payload = {
                "age": int(age),
                "gender": gender,
                "study_hours_per_day": float(study_hours),
                "attendance_percentage": float(attendance),
                "previous_exam_marks": float(previous_marks),
                "assignment_completion_percentage": float(assignment_completion),
                "sleep_hours": float(sleep_hours),
                "internet_access": internet_access,
                "extracurricular_activities": extracurricular,
            }
            input_df = pd.DataFrame([input_payload], columns=FEATURE_COLUMNS)
            raw_pred = float(model.predict(input_df)[0])
            predicted_marks = float(np.clip(raw_pred, 0.0, 100.0))
            category = categorize_performance(predicted_marks)

            st.session_state["last_prediction"] = {
                "student_name": cleaned_name,
                "inputs": input_payload,
                "predicted_marks": predicted_marks,
                "category": category,
            }

    # Display Latest Prediction Result
    if "last_prediction" in st.session_state:
        res = st.session_state["last_prediction"]
        name = res["student_name"]
        pred = res["predicted_marks"]
        cat = res["category"]
        cat_color = CATEGORY_COLORS[cat]
        cat_bg = CATEGORY_BG[cat]
        inp = res["inputs"]

        st.markdown("### Prediction Result")

        st.markdown(
            f"""
            <div class="result-hero">
                <div style="display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 1rem;">
                    <div>
                        <div style="font-size: 0.85rem; color: #64748B; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em;">
                            Predicted Performance Summary
                        </div>
                        <div style="font-size: 1.55rem; font-weight: 700; color: #0F2942; margin-top: 0.2rem;">
                            {name}
                        </div>
                        <div style="font-size: 0.88rem; color: #475569; margin-top: 0.2rem;">
                            Age {inp['age']} &bull; {inp['gender']} &bull; Internet: {inp['internet_access']} &bull; Extracurricular: {inp['extracurricular_activities']}
                        </div>
                    </div>
                    <div style="text-align: right;">
                        <div class="result-score">{pred:.1f}<span style="font-size: 1.2rem; color: #64748B; font-weight: 600;"> / 100</span></div>
                        <div style="margin-top: 0.45rem;">
                            <span class="category-pill" style="color: {cat_color}; background: {cat_bg}; border: 1px solid {cat_color}44;">
                                {cat} ({CATEGORY_RANGES[cat]})
                            </span>
                        </div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.progress(int(round(pred)), text=f"Predicted Score: {pred:.1f}% out of 100")

        res_col1, res_col2 = st.columns([1.15, 1])

        with res_col1:
            with st.container(border=True):
                st.markdown(
                    '<div class="section-title">Personalized Study Suggestions</div>'
                    '<div class="section-subtitle">Actionable recommendations tailored to your submitted profile</div>',
                    unsafe_allow_html=True,
                )
                tips = generate_study_suggestions(inp, pred)
                for priority, message in tips:
                    css_cls = "suggestion-card"
                    if priority == "high":
                        css_cls += " high"
                    elif priority == "good":
                        css_cls += " good"
                    st.markdown(f'<div class="{css_cls}">{message}</div>', unsafe_allow_html=True)

        with res_col2:
            with st.container(border=True):
                st.markdown(
                    '<div class="section-title">Student vs Dataset Average</div>'
                    '<div class="section-subtitle">Normalized comparison across key academic indicators</div>',
                    unsafe_allow_html=True,
                )
                metrics_labels = [
                    "Predicted\nMarks",
                    "Previous\nMarks",
                    "Attendance\n(%)",
                    "Assignments\n(%)",
                    "Study Hrs\n(x10)",
                    "Sleep Hrs\n(x10)",
                ]
                student_vals = [
                    pred,
                    inp["previous_exam_marks"],
                    inp["attendance_percentage"],
                    inp["assignment_completion_percentage"],
                    min(inp["study_hours_per_day"] * 10, 100),
                    min(inp["sleep_hours"] * 10, 100),
                ]
                avg_vals = [
                    df[TARGET_COLUMN].mean(),
                    df["previous_exam_marks"].mean(),
                    df["attendance_percentage"].mean(),
                    df["assignment_completion_percentage"].mean(),
                    min(df["study_hours_per_day"].mean() * 10, 100),
                    min(df["sleep_hours"].mean() * 10, 100),
                ]

                x = np.arange(len(metrics_labels))
                width = 0.36
                fig_cmp, ax_cmp = plt.subplots(figsize=(5.6, 3.75), dpi=130)
                ax_cmp.bar(x - width / 2, student_vals, width, label=name.split()[0], color="#2563EB")
                ax_cmp.bar(x + width / 2, avg_vals, width, label="Dataset Avg", color="#94A3B8")
                ax_cmp.set_xticks(x)
                ax_cmp.set_xticklabels(metrics_labels, fontsize=8)
                ax_cmp.set_ylim(0, 110)
                ax_cmp.set_ylabel("Scale (0–100)")
                ax_cmp.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0")
                sns.despine(ax=ax_cmp)
                fig_cmp.tight_layout()
                st.pyplot(fig_cmp, use_container_width=True)
                plt.close(fig_cmp)

        # Tier Legend Card
        st.info(
            "**Performance Category Scale:**  "
            "**Excellent:** 80–100  |  **Good:** 60–79  |  **Average:** 40–59  |  **Poor:** Below 40"
        )


# ---------------------------------------------------------------------------
# PAGE 3: MODEL EVALUATION
# ---------------------------------------------------------------------------
elif page == "Model Evaluation":
    render_hero(
        "Model Evaluation & Diagnostics",
        "Performance metrics, baseline comparison, residual analysis, and feature coefficients on the held-out 20% test set.",
    )

    eval_data = evaluate_model_on_split(model, df)
    tm = eval_data["test_metrics"]
    bm = eval_data["baseline_metrics"]

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(
            render_kpi_card("MAE (Test)", f"{tm['MAE']:.2f}", "Mean Absolute Error (marks)"),
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            render_kpi_card("MSE (Test)", f"{tm['MSE']:.2f}", "Mean Squared Error", "indigo"),
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            render_kpi_card("RMSE (Test)", f"{tm['RMSE']:.2f}", "Root Mean Squared Error", "amber"),
            unsafe_allow_html=True,
        )
    with m4:
        st.markdown(
            render_kpi_card("R² Score (Test)", f"{tm['R2']:.4f}", f"5-Fold CV: {eval_data['cv_r2_mean']:.4f} ± {eval_data['cv_r2_std']:.4f}", "green"),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    # Comparison Table
    with st.container(border=True):
        st.markdown(
            '<div class="section-title">Linear Regression vs Naive Mean Baseline</div>'
            '<div class="section-subtitle">Comparing our trained model against a dummy predictor that always outputs the training average</div>',
            unsafe_allow_html=True,
        )
        comp_df = pd.DataFrame(
            [
                {"Model": "Naive Baseline (Mean)", **{k: round(v, 4) for k, v in bm.items()}},
                {"Model": "Linear Regression (Train)", **{k: round(v, 4) for k, v in eval_data["train_metrics"].items()}},
                {"Model": "Linear Regression (Test)", **{k: round(v, 4) for k, v in tm.items()}},
            ]
        )
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

    # Plots: Actual vs Predicted + Residuals
    ec1, ec2 = st.columns(2)
    with ec1:
        with st.container(border=True):
            st.markdown(
                '<div class="section-title">Actual vs Predicted Marks (Test Set)</div>'
                '<div class="section-subtitle">Points closer to the dashed diagonal line indicate higher accuracy</div>',
                unsafe_allow_html=True,
            )
            fig_avp, ax_avp = plt.subplots(figsize=(6.2, 4.0), dpi=130)
            sns.scatterplot(
                x=eval_data["y_test"],
                y=eval_data["y_test_pred"],
                color="#2563EB",
                alpha=0.72,
                s=46,
                edgecolor="#FFFFFF",
                ax=ax_avp,
            )
            lims = [
                min(eval_data["y_test"].min(), eval_data["y_test_pred"].min()) - 3,
                max(eval_data["y_test"].max(), eval_data["y_test_pred"].max()) + 3,
            ]
            ax_avp.plot(lims, lims, color="#DC2626", linestyle="--", linewidth=1.6, label="Ideal Fit (y = x)")
            ax_avp.set_xlabel("Actual Exam Marks")
            ax_avp.set_ylabel("Predicted Exam Marks")
            ax_avp.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0")
            sns.despine(ax=ax_avp)
            fig_avp.tight_layout()
            st.pyplot(fig_avp, use_container_width=True)
            plt.close(fig_avp)

    with ec2:
        with st.container(border=True):
            st.markdown(
                '<div class="section-title">Residual Error Distribution (Test Set)</div>'
                '<div class="section-subtitle">Errors centered near 0 indicate an unbiased linear fit</div>',
                unsafe_allow_html=True,
            )
            fig_res, ax_res = plt.subplots(figsize=(6.2, 4.0), dpi=130)
            sns.histplot(eval_data["residuals"], bins=18, kde=True, color="#059669", alpha=0.55, edgecolor="#FFFFFF", ax=ax_res)
            ax_res.axvline(0, color="#DC2626", linestyle="--", linewidth=1.6, label="Zero Error")
            ax_res.set_xlabel("Residual (Actual − Predicted Marks)")
            ax_res.set_ylabel("Count")
            ax_res.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0")
            sns.despine(ax=ax_res)
            fig_res.tight_layout()
            st.pyplot(fig_res, use_container_width=True)
            plt.close(fig_res)

    # Feature Coefficient Importance
    with st.container(border=True):
        st.markdown(
            '<div class="section-title">Learned Feature Coefficients</div>'
            '<div class="section-subtitle">Effect of each standardized numeric feature (+1 std dev) and one-hot category on predicted marks</div>',
            unsafe_allow_html=True,
        )
        coef_df = eval_data["coef_df"]
        fig_coef, ax_coef = plt.subplots(figsize=(9.5, 4.4), dpi=130)
        bar_colors = ["#2563EB" if v >= 0 else "#DC2626" for v in coef_df["Coefficient"]]
        ax_coef.barh(coef_df["Feature"], coef_df["Coefficient"], color=bar_colors, height=0.65)
        ax_coef.axvline(0, color="#475569", linewidth=1.0)
        ax_coef.set_xlabel("Coefficient Weight (Impact on Final Exam Marks)")
        sns.despine(ax=ax_coef)
        fig_coef.tight_layout()
        st.pyplot(fig_coef, use_container_width=True)
        plt.close(fig_coef)


# ---------------------------------------------------------------------------
# PAGE 4: ABOUT & DATASET
# ---------------------------------------------------------------------------
elif page == "About & Dataset":
    render_hero(
        "About the Project & Dataset",
        "Documentation of the ML pipeline, synthetic dataset schema, and grading methodology.",
    )

    st.warning(
        "**Synthetic Data Notice:** `student_performance.csv` contains **600 computer-generated synthetic student records** "
        "created strictly for academic demonstration and Machine Learning training. It does not represent real individuals."
    )

    a1, a2 = st.columns(2)
    with a1:
        with st.container(border=True):
            st.markdown(
                '<div class="section-title">Machine Learning Workflow</div>'
                '<div class="section-subtitle">End-to-end Scikit-learn Pipeline</div>'
                '<ol style="color:#334155; line-height:1.8; font-size:0.93rem;">'
                '<li><strong>Data Audit:</strong> Check missing cells, duplicates, and valid target ranges (0–100).</li>'
                '<li><strong>Strict Train-Test Split:</strong> 80% training / 20% testing before fitting any transformer.</li>'
                '<li><strong>Preprocessing:</strong> Median imputation + <code>StandardScaler</code> for numeric features; '
                'most-frequent imputation + <code>OneHotEncoder</code> for categorical features.</li>'
                '<li><strong>Modeling:</strong> Multiple Linear Regression inside a single <code>Pipeline</code>.</li>'
                '<li><strong>Evaluation:</strong> MAE, MSE, RMSE, R² Score, 5-fold CV, and Naive Mean Baseline comparison.</li>'
                '<li><strong>Persistence:</strong> Full pipeline saved to <code>student_model.pkl</code> via Joblib.</li>'
                '</ol>',
                unsafe_allow_html=True,
            )

    with a2:
        with st.container(border=True):
            st.markdown(
                '<div class="section-title">Performance Category Criteria</div>'
                '<div class="section-subtitle">Mapping predicted marks (0–100) to categories</div>'
                '<table style="width:100%; border-collapse:collapse; font-size:0.93rem;">'
                '<tr style="border-bottom:1px solid #E2E8F0; text-align:left;">'
                '<th style="padding:0.55rem;">Category</th><th style="padding:0.55rem;">Marks Range</th><th style="padding:0.55rem;">Meaning</th></tr>'
                '<tr style="border-bottom:1px solid #F1F5F9;"><td style="padding:0.55rem; color:#059669; font-weight:700;">Excellent</td>'
                '<td style="padding:0.55rem;">80 – 100</td><td style="padding:0.55rem;">Distinction / Top Tier</td></tr>'
                '<tr style="border-bottom:1px solid #F1F5F9;"><td style="padding:0.55rem; color:#2563EB; font-weight:700;">Good</td>'
                '<td style="padding:0.55rem;">60 – 79</td><td style="padding:0.55rem;">Strong Academic Standing</td></tr>'
                '<tr style="border-bottom:1px solid #F1F5F9;"><td style="padding:0.55rem; color:#D97706; font-weight:700;">Average</td>'
                '<td style="padding:0.55rem;">40 – 59</td><td style="padding:0.55rem;">Needs Targeted Improvement</td></tr>'
                '<tr><td style="padding:0.55rem; color:#DC2626; font-weight:700;">Poor</td>'
                '<td style="padding:0.55rem;">Below 40</td><td style="padding:0.55rem;">At Risk / Immediate Support</td></tr>'
                '</table>',
                unsafe_allow_html=True,
            )

    with st.container(border=True):
        st.markdown(
            '<div class="section-title">Dataset Summary Statistics</div>'
            '<div class="section-subtitle">Numeric overview of all 600 synthetic student records</div>',
            unsafe_allow_html=True,
        )
        st.dataframe(df.describe().round(2), use_container_width=True)


# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown(
    '<div class="footer-note">'
    "Student Performance Prediction System &bull; Built with Python, Scikit-learn, Pandas, Matplotlib, Seaborn &amp; Streamlit "
    "&bull; Educational Project (Synthetic Sample Dataset)"
    "</div>",
    unsafe_allow_html=True,
)
