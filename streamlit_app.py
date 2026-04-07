import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import time
import warnings
from typing import Optional
from pathlib import Path
import re
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
        page_title="ADS Observatory | SEO Voice Search ML Dashboard",
        page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed"
)

ADS_TOKENS = {
        "surface": "#131313",
        "surface_container_low": "#1c1b1b",
        "surface_container": "#201f1f",
        "surface_container_high": "#2a2a2a",
        "surface_variant": "#353534",
        "outline_variant": "#424754",
        "primary": "#adc6ff",
        "primary_container": "#4d8eff",
        "tertiary": "#98da27",
        "on_surface": "#e5e2e1",
        "on_surface_variant": "#c2c6d6",
        "outline": "#8c909f",
}


def inject_ads_theme():
        """Inject CSS/HTML to match the Stitch 'ADS Observatory' design system."""
        st.markdown(
                f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Manrope:wght@700;800&family=Space+Grotesk:wght@400;500;700&display=swap');

:root {{
    --ads-surface: {ADS_TOKENS['surface']};
    --ads-surface-container-low: {ADS_TOKENS['surface_container_low']};
    --ads-surface-container: {ADS_TOKENS['surface_container']};
    --ads-surface-container-high: {ADS_TOKENS['surface_container_high']};
    --ads-surface-variant: {ADS_TOKENS['surface_variant']};
    --ads-outline-variant: {ADS_TOKENS['outline_variant']};
    --ads-primary: {ADS_TOKENS['primary']};
    --ads-primary-container: {ADS_TOKENS['primary_container']};
    --ads-tertiary: {ADS_TOKENS['tertiary']};
    --ads-on-surface: {ADS_TOKENS['on_surface']};
    --ads-on-surface-variant: {ADS_TOKENS['on_surface_variant']};
    --ads-outline: {ADS_TOKENS['outline']};
    --ads-radius: 12px;
}}

/* App canvas */
.stApp {{
    background: var(--ads-surface);
    color: var(--ads-on-surface);
    font-family: Inter, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    overflow-x: hidden;
}}

/* Make room for fixed top bar */
.main .block-container {{
    padding-top: 1.25rem;
    padding-bottom: 2.75rem;
    padding-left: 1.25rem;
    padding-right: 1.25rem;
    max-width: 1400px;
}}

/* Hide Streamlit default header/footer chrome */
header[data-testid="stHeader"], footer {{
    visibility: hidden;
    height: 0;
}}

/* Hide sidebar entirely (use top nav instead) */
section[data-testid="stSidebar"] {{
    display: none;
}}
button[title="View sidebar"], button[title="Hide sidebar"] {{
    display: none;
}}

/* Headings */
.ads-h1 {{
    font-family: Manrope, Inter, sans-serif;
    font-weight: 800;
    font-size: 2.25rem;
    letter-spacing: -0.02em;
    margin: 0 0 0.25rem 0;
}}
.ads-subtitle {{
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    font-family: "Space Grotesk", Inter, sans-serif;
    font-weight: 600;
    font-size: 0.80rem;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: var(--ads-tertiary);
}}

/* Glass cards */
.ads-glass {{
    background: rgba(53, 53, 52, 0.40);
    border: 1px solid rgba(255, 255, 255, 0.06);
    border-radius: var(--ads-radius);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
}}
.ads-card {{
    background: var(--ads-surface-container);
    border: 1px solid rgba(255, 255, 255, 0.06);
    border-radius: var(--ads-radius);
}}

/* Consistent vertical rhythm inside pages */
.ads-glass, .ads-card {{
    margin-bottom: 0.85rem;
}}
div[data-testid="stVerticalBlock"] > div {{
    gap: 0.85rem;
}}
.ads-kpi-label {{
    color: rgba(148, 163, 184, 0.85);
    font-family: "Space Grotesk", Inter, sans-serif;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    font-size: 0.70rem;
    margin-bottom: 0.35rem;
}}
.ads-kpi-value {{
    font-family: "Space Grotesk", Inter, sans-serif;
    font-weight: 800;
    font-size: 1.75rem;
}}
.ads-muted {{
    color: rgba(194, 198, 214, 0.88);
}}

/* Make general text more readable */
.stMarkdown p, .stMarkdown li {{
    font-size: 0.96rem;
    line-height: 1.75;
    color: rgba(229, 226, 225, 0.92);
}}

/* Dataframes */
div[data-testid="stDataFrame"] {{
    border-radius: var(--ads-radius);
    overflow: hidden;
    border: 1px solid rgba(255, 255, 255, 0.06);
}}

/* Themed scrollbars for dataset tables (vertical + horizontal) */
div[data-testid="stDataFrame"] * {{
    scrollbar-width: thin;
    scrollbar-color: rgba(173, 198, 255, 0.45) rgba(28, 27, 27, 0.55);
}}
div[data-testid="stDataFrame"] ::-webkit-scrollbar {{
    width: 10px;
    height: 10px;
}}
div[data-testid="stDataFrame"] ::-webkit-scrollbar-track {{
    background: rgba(28, 27, 27, 0.55);
    border-radius: 999px;
}}
div[data-testid="stDataFrame"] ::-webkit-scrollbar-thumb {{
    background: linear-gradient(180deg, rgba(173, 198, 255, 0.55), rgba(77, 142, 255, 0.45));
    border-radius: 999px;
    border: 2px solid rgba(28, 27, 27, 0.55);
}}
div[data-testid="stDataFrame"] ::-webkit-scrollbar-thumb:hover {{
    background: linear-gradient(180deg, rgba(173, 198, 255, 0.70), rgba(77, 142, 255, 0.60));
}}
div[data-testid="stDataFrame"] ::-webkit-scrollbar-corner {{
    background: rgba(28, 27, 27, 0.55);
}}

/* Plotly background */
div[data-testid="stPlotlyChart"] > div {{
    border-radius: var(--ads-radius);
    overflow: hidden;
    border: 1px solid rgba(255, 255, 255, 0.06);
    background: rgba(32, 31, 31, 0.55);
}}

/* Top app bar */
.ads-topbar {{
    position: relative;
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.90rem 1.15rem;
    margin-bottom: 0.55rem;
    background:
        radial-gradient(circle at 10% 20%, rgba(173, 198, 255, 0.10), transparent 55%),
        rgba(28, 27, 27, 0.58);
    backdrop-filter: blur(18px);
    border: 1px solid rgba(255, 255, 255, 0.06);
    border-radius: var(--ads-radius);
}}
.ads-topbar__title {{
    color: var(--ads-primary);
    font-family: Manrope, Inter, sans-serif;
    font-weight: 900;
    letter-spacing: -0.012em;
    font-size: 1.05rem;
}}
.ads-topbar__right {{
    display: flex;
    align-items: center;
    gap: 0.75rem;
    color: rgba(148, 163, 184, 0.75);
    font-family: "Space Grotesk", Inter, sans-serif;
    font-size: 0.75rem;
}}

/* Top navigation (tabs styled as a glass nav bar) */
.stTabs {{
    margin-top: 0.15rem;
}}
.stTabs [data-baseweb="tab-list"] {{
    gap: 0.25rem;
    padding: 0.35rem;
    border-radius: var(--ads-radius);
    background: rgba(28, 27, 27, 0.52);
    border: 1px solid rgba(255, 255, 255, 0.06);
    backdrop-filter: blur(16px);
    align-items: center;
}}
.stTabs [data-baseweb="tab"] {{
    padding: 0.55rem 0.90rem;
    border-radius: 10px;
    color: rgba(194, 198, 214, 0.85);
    font-family: "Space Grotesk", Inter, sans-serif;
    font-weight: 700;
    border: 1px solid transparent;
    transition: background 160ms ease, border-color 160ms ease, color 160ms ease;
}}
.stTabs [data-baseweb="tab"]:hover {{
    background: rgba(32, 31, 31, 0.50);
    border-color: rgba(255, 255, 255, 0.06);
}}
.stTabs [aria-selected="true"] {{
    background:
        radial-gradient(circle at 20% 20%, rgba(173, 198, 255, 0.14), transparent 60%),
        rgba(32, 31, 31, 0.70) !important;
    color: var(--ads-primary) !important;
    border-color: rgba(173, 198, 255, 0.18) !important;
    box-shadow: 0 0 0 1px rgba(77, 142, 255, 0.12) inset;
}}

/* Remove Streamlit's default active underline/highlight so pills look clean */
.stTabs [data-baseweb="tab-highlight"] {{
    display: none !important;
}}
.stTabs [data-baseweb="tab-border"] {{
    display: none !important;
}}

/* List styling for readability inside large cards */
.ads-list {{
    margin: 0.65rem 0 0 0;
    padding-left: 1.10rem;
}}
.ads-list li {{
    margin: 0.55rem 0;
    color: rgba(229, 226, 225, 0.92);
}}
.ads-status {{
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.45rem 0.75rem;
    border-radius: 999px;
    font-family: "Space Grotesk", Inter, sans-serif;
    font-size: 0.75rem;
    border: 1px solid rgba(152, 218, 39, 0.18);
    background: rgba(107, 160, 0, 0.15);
    color: var(--ads-tertiary);
}}
.ads-status--warn {{
    border-color: rgba(255, 180, 171, 0.18);
    background: rgba(147, 0, 10, 0.18);
    color: #ffb4ab;
}}
</style>
""",
                unsafe_allow_html=True,
        )


def render_topbar():
    st.markdown(
        """
<div class="ads-topbar">
    <div class="ads-topbar__title">ADS | SEO Voice Search ML Dashboard</div>
    <div class="ads-topbar__right"></div>
</div>
""",
        unsafe_allow_html=True,
    )


def apply_plotly_ads_theme(fig: go.Figure, title: Optional[str] = None) -> go.Figure:
        if title:
                fig.update_layout(title=title)
        fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Inter", color=ADS_TOKENS["on_surface"]),
                title_font=dict(family="Manrope", color=ADS_TOKENS["on_surface"], size=18),
                legend=dict(font=dict(color=ADS_TOKENS["on_surface_variant"])),
                margin=dict(l=24, r=24, t=50, b=24),
                height=420,
        )
        fig.update_xaxes(
                gridcolor="rgba(255,255,255,0.06)",
                zerolinecolor="rgba(255,255,255,0.10)",
                linecolor="rgba(255,255,255,0.10)",
                tickfont=dict(color=ADS_TOKENS["on_surface_variant"]),
                title_font=dict(color=ADS_TOKENS["on_surface_variant"]),
        )
        fig.update_yaxes(
                gridcolor="rgba(255,255,255,0.06)",
                zerolinecolor="rgba(255,255,255,0.10)",
                linecolor="rgba(255,255,255,0.10)",
                tickfont=dict(color=ADS_TOKENS["on_surface_variant"]),
                title_font=dict(color=ADS_TOKENS["on_surface_variant"]),
        )
        return fig


def kpi_card(label: str, value: str, supporting: Optional[str] = None, accent: str = "primary"):
        accent_color = ADS_TOKENS["primary"] if accent == "primary" else ADS_TOKENS["tertiary"]
        supporting_html = f"<div class='ads-muted' style='margin-top:0.15rem; font-size:0.80rem;'>{supporting}</div>" if supporting else ""
        st.markdown(
                f"""
<div class="ads-glass" style="padding: 1.15rem 1.25rem;">
    <div class="ads-kpi-label">{label}</div>
    <div class="ads-kpi-value" style="color:{accent_color};">{value}</div>
    {supporting_html}
</div>
""",
                unsafe_allow_html=True,
        )


inject_ads_theme()

# Data loading and caching
@st.cache_data
def load_data():
    """Load and preprocess the dataset"""
    candidates = [
        ("Labeled Dataset.csv", "Training Dataset (Labeled Features)"),
        ("df_merged_cleaned_processed.csv", "Prep Artifact (Merged/Cleaned, Unlabeled)"),
    ]

    for path, label in candidates:
        try:
            df = pd.read_csv(path)
            # Only use datasets that contain the supervised target.
            if "class" not in df.columns:
                continue
            return df, path, label
        except FileNotFoundError:
            continue

    st.error(
        "❌ Could not find a labeled dataset with a 'class' column. "
        "Expected 'Labeled Dataset.csv' to include the supervised target column."
    )
    return None, None, None


def style_missing_values(df: pd.DataFrame) -> "pd.io.formats.style.Styler":
    def _missing_style(val):
        if pd.isna(val):
            return "background-color: rgba(255,180,171,0.14); color: rgba(255,180,171,0.92);"
        return ""

    return df.style.applymap(_missing_style)


def _normalize_headers(columns) -> list[str]:
    normalized = []
    for idx, col in enumerate(columns):
        text = str(col).strip()
        if not text or text.lower() == "nan":
            text = f"Column {idx + 1}"
        normalized.append(text)
    return normalized


def _find_header_row(raw_df: pd.DataFrame, required_tokens: list[str], scan_rows: int = 40) -> Optional[int]:
    tokens = [token.strip().lower() for token in required_tokens]
    best_idx = None
    best_score = -1
    best_density = -1

    for idx, row in raw_df.head(scan_rows).iterrows():
        cells = [str(v).strip().lower() for v in row.tolist()]
        non_empty = [c for c in cells if c and c != "nan"]
        if not non_empty:
            continue

        score = sum(1 for token in tokens if any(token in cell for cell in non_empty))
        density = len(non_empty)

        if score > best_score or (score == best_score and density > best_density):
            best_idx = int(idx)
            best_score = score
            best_density = density

        if score == len(tokens):
            return int(idx)

    return best_idx if best_score > 0 else None


def _load_voice_queries_dataset(path: str) -> tuple[pd.DataFrame, dict]:
    raw = pd.read_excel(path, header=None)
    header_row = _find_header_row(raw, ["Sr #", "Questions / Keyword"], scan_rows=30)
    if header_row is None:
        raise ValueError("Unable to detect header row for voice queries dataset.")

    headers = _normalize_headers(raw.iloc[header_row].tolist())
    df = raw.iloc[header_row + 1 :].copy()
    df.columns = headers
    raw_rows_after_header = len(df)
    df = df.dropna(how="all")

    query_col = next((c for c in df.columns if "question" in c.lower() or "keyword" in c.lower()), None)
    domain_col = next((c for c in df.columns if "domain" in c.lower()), None)

    if query_col:
        df[query_col] = df[query_col].astype(str).str.strip()
        df = df[(df[query_col] != "") & (df[query_col].str.lower() != "nan")]

    if domain_col:
        df[domain_col] = df[domain_col].replace("nan", np.nan).ffill()

    df = df.reset_index(drop=True)
    meta = {
        "header_row": int(header_row),
        "raw_rows_after_header": int(raw_rows_after_header),
        "usable_rows": int(len(df)),
        "query_col": query_col,
        "domain_col": domain_col,
    }
    return df, meta


def _load_pages_against_queries_dataset(path: str) -> tuple[pd.DataFrame, dict]:
    raw = pd.read_excel(path, header=None)
    header_row = _find_header_row(raw, ["Rank Position", "URL", "Google Assistant Reads"], scan_rows=40)
    if header_row is None:
        raise ValueError("Unable to detect header row for pages-against-queries dataset.")

    data = raw.iloc[header_row + 1 :].reset_index(drop=True)
    records = []
    skipped_rows = 0
    current_query_id = None
    current_query_text = None

    for _, row in data.iterrows():
        rank_cell = "" if pd.isna(row.iloc[0]) else str(row.iloc[0]).strip()
        url_cell = "" if pd.isna(row.iloc[1]) else str(row.iloc[1]).strip()
        read_cell = "" if len(row) < 3 or pd.isna(row.iloc[2]) else str(row.iloc[2]).strip()

        if not rank_cell and not url_cell:
            continue

        query_match = re.match(r"^Q\s*(\d+)\s*[:.]?$", rank_cell, flags=re.IGNORECASE)
        if query_match:
            current_query_id = f"Q{query_match.group(1)}"
            if url_cell and url_cell.lower() != "nan":
                current_query_text = url_cell
            continue

        rank_val = pd.to_numeric(rank_cell, errors="coerce")
        if pd.notna(rank_val):
            if url_cell and url_cell.lower() != "nan":
                records.append(
                    {
                        "Query ID": current_query_id,
                        "Voice Query": current_query_text,
                        "Rank Position": int(rank_val),
                        "URL": url_cell,
                        "Google Assistant Reads": read_cell if read_cell and read_cell.lower() != "nan" else np.nan,
                    }
                )
            else:
                skipped_rows += 1
        else:
            skipped_rows += 1

    df = pd.DataFrame(records)
    meta = {
        "header_row": int(header_row),
        "raw_rows_after_header": int(len(data)),
        "usable_rows": int(len(df)),
        "skipped_noise_rows": int(skipped_rows),
    }
    return df, meta


def _load_merged_dataset(path: str) -> tuple[pd.DataFrame, dict]:
    raw = pd.read_excel(path)
    raw.columns = _normalize_headers(raw.columns)
    raw_rows = len(raw)

    df = raw.dropna(how="all").copy()
    dropped_non_url_rows = 0
    if "URL" in df.columns:
        url_as_text = df["URL"].astype(str).str.strip()
        valid_url_mask = url_as_text.str.startswith("http")
        dropped_non_url_rows = int((~valid_url_mask).sum())
        df = df[valid_url_mask]

    df = df.reset_index(drop=True)
    meta = {
        "raw_rows": int(raw_rows),
        "usable_rows": int(len(df)),
        "dropped_non_url_rows": int(dropped_non_url_rows),
    }
    return df, meta


def _load_processed_merged_csv(path: str) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(path)
    df.columns = _normalize_headers(df.columns)
    meta = {
        "usable_rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
    }
    return df, meta


@st.cache_data
def load_supporting_datasets() -> tuple[dict, dict]:
    sources = {}
    errors = {}

    dataset_specs = [
        ("pages_against_queries", "List of Pages against queries.xlsx", _load_pages_against_queries_dataset),
        ("voice_queries", "List of voice queries.xlsx", _load_voice_queries_dataset),
        ("merged_dataset", "Merged Dataset.xlsx", _load_merged_dataset),
        ("merged_processed_csv", "df_merged_cleaned_processed.csv", _load_processed_merged_csv),
    ]

    for key, path, loader in dataset_specs:
        if not Path(path).exists():
            errors[path] = "File not found"
            continue

        try:
            df, meta = loader(path)
            sources[key] = {
                "name": path,
                "df": df,
                "meta": meta,
            }
        except Exception as exc:
            errors[path] = str(exc)

    return sources, errors


def _find_column_with_tokens(df: pd.DataFrame, tokens: list[str]) -> Optional[str]:
    token_set = [t.lower() for t in tokens]
    for col in df.columns:
        col_text = str(col).strip().lower()
        if all(token in col_text for token in token_set):
            return col
    return None


def _extract_query_intent(text: str) -> str:
    q = str(text).strip().lower()
    if not q or q == "nan":
        return "Unknown"
    if "near me" in q:
        return "Local Intent (Near Me)"
    if re.search(r"\bwhy\b", q):
        return "Why Intent"
    if re.search(r"\bhow\b", q):
        return "How Intent"
    if re.search(r"\bwhat\b", q):
        return "What Intent"
    if re.search(r"\bwhere\b", q):
        return "Where Intent"
    if re.search(r"\bwhen\b", q):
        return "When Intent"
    if re.search(r"\blist\b", q):
        return "List Intent"
    if re.search(r"\bbest\b|\btop\b", q):
        return "Best/Top Intent"
    return "Other Intent"


def _https_share_percent(series: pd.Series) -> Optional[float]:
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().mean() > 0.5:
        return float((numeric.fillna(0) > 0).mean() * 100)

    text = series.astype(str).str.strip().str.lower()
    valid = text[text.notna()]
    if len(valid) == 0:
        return None
    return float(valid.str.contains("https").mean() * 100)


def render_supporting_dataset_analysis(sources: dict, errors: dict):
    st.markdown(
        """
<div class="ads-glass" style="padding: 1.0rem 1.25rem; margin-top: 1.0rem; margin-bottom: 0.75rem;">
  <div style="font-family: Manrope, Inter, sans-serif; font-weight: 900; font-size: 1.05rem;">Voice SEO Case Study Across All Datasets (Live Computed)</div>
  <div class="ads-muted" style="margin-top:0.25rem; font-size: 0.85rem;">Every number and statement below is computed at runtime from project files after minimal cleaning (header alignment, noise-row filtering, URL validation).</div>
</div>
""",
        unsafe_allow_html=True,
    )

    if errors:
        st.warning("Some files could not be parsed; shown insights use only successfully loaded sources.")
        for file_name, error_text in errors.items():
            st.caption(f"{file_name}: {error_text}")

    if not sources:
        st.info("No additional datasets loaded for case-study analysis.")
        return

    voice = sources.get("voice_queries", {}).get("df")
    voice_meta = sources.get("voice_queries", {}).get("meta", {})
    pages = sources.get("pages_against_queries", {}).get("df")
    pages_meta = sources.get("pages_against_queries", {}).get("meta", {})
    merged = sources.get("merged_dataset", {}).get("df")
    merged_meta = sources.get("merged_dataset", {}).get("meta", {})
    merged_processed = sources.get("merged_processed_csv", {}).get("df")

    query_col = voice_meta.get("query_col") if voice_meta else None
    domain_col = voice_meta.get("domain_col") if voice_meta else None

    total_voice_queries = int(len(voice)) if isinstance(voice, pd.DataFrame) else 0
    total_query_domains = int(voice[domain_col].nunique()) if isinstance(voice, pd.DataFrame) and domain_col in voice.columns else 0
    total_mapped_urls = int(pages["URL"].nunique()) if isinstance(pages, pd.DataFrame) and "URL" in pages.columns else 0
    total_mapped_query_groups = int(pages["Query ID"].nunique()) if isinstance(pages, pd.DataFrame) and "Query ID" in pages.columns else 0
    total_merged_rows = int(len(merged)) if isinstance(merged, pd.DataFrame) else 0

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        kpi_card("Voice Queries", f"{total_voice_queries:,}", supporting="Query inventory", accent="primary")
    with k2:
        kpi_card("Domains", f"{total_query_domains:,}", supporting="Topic clusters", accent="primary")
    with k3:
        kpi_card("Mapped URLs", f"{total_mapped_urls:,}", supporting="Pages against queries", accent="tertiary")
    with k4:
        kpi_card("Query Groups", f"{total_mapped_query_groups:,}", supporting="Q-series coverage", accent="primary")
    with k5:
        kpi_card("Merged Rows", f"{total_merged_rows:,}", supporting="Validated URL rows", accent="tertiary")

    highlights = []
    if isinstance(voice, pd.DataFrame) and query_col in voice.columns:
        avg_query_len = float(voice[query_col].astype(str).str.split().str.len().mean()) if len(voice) else 0.0
        highlights.append(f"Voice query set contains {len(voice):,} usable prompts with an average length of {avg_query_len:.1f} words.")
    if isinstance(pages, pd.DataFrame) and {"Query ID", "URL"}.issubset(pages.columns):
        avg_urls_per_query = float(pages.groupby("Query ID")["URL"].nunique().mean()) if len(pages) else 0.0
        highlights.append(f"Pages-against-queries mapping yields {pages['URL'].nunique():,} unique URLs and {avg_urls_per_query:.1f} URLs per query group on average.")
    if isinstance(merged, pd.DataFrame):
        highlights.append(
            f"Merged dataset keeps {len(merged):,} URL-valid rows after dropping {merged_meta.get('dropped_non_url_rows', 0):,} metadata/non-URL rows."
        )

    if highlights:
        st.markdown(
            "<div class='ads-card' style='padding: 1.0rem 1.25rem;'><div style='font-family: Manrope, Inter, sans-serif; font-weight: 800; font-size: 1.02rem; margin-bottom: 0.25rem;'>Case Study Highlights</div><ul class='ads-list'>"
            + "".join(f"<li>{line}</li>" for line in highlights)
            + "</ul></div>",
            unsafe_allow_html=True,
        )

    if isinstance(voice, pd.DataFrame) and query_col in voice.columns:
        st.markdown(
            """
<div class="ads-glass" style="padding: 1.0rem 1.25rem; margin-top: 0.75rem; margin-bottom: 0.5rem;">
  <div style="font-family: Manrope, Inter, sans-serif; font-weight: 800; font-size: 1.02rem;">1) Voice Query Intent Landscape</div>
</div>
""",
            unsafe_allow_html=True,
        )
        query_series = voice[query_col].astype(str).str.strip()
        query_series = query_series[(query_series != "") & (query_series.str.lower() != "nan")]
        intent_counts = query_series.apply(_extract_query_intent).value_counts()

        c_left, c_right = st.columns([7, 5])
        with c_left:
            if not intent_counts.empty:
                fig = px.bar(
                    x=intent_counts.index,
                    y=intent_counts.values,
                    labels={"x": "Intent Type", "y": "Query Count"},
                    title="Intent Distribution in Voice Query List",
                    color_discrete_sequence=[ADS_TOKENS["primary_container"]],
                )
                fig.update_layout(showlegend=False)
                apply_plotly_ads_theme(fig)
                st.plotly_chart(fig, use_container_width=True)

        with c_right:
            st.markdown(
                f"""
<div class="ads-card" style="padding: 1rem 1.1rem; background: rgba(32,31,31,0.6);">
  <div style="font-family: Manrope, Inter, sans-serif; font-weight: 800; font-size: 0.98rem;">Parsing Notes</div>
  <ul class="ads-list">
    <li>Detected header row: Excel row {voice_meta.get('header_row', 0) + 1}</li>
    <li>Usable query rows: {voice_meta.get('usable_rows', len(voice)):,}</li>
    <li>Raw rows after header: {voice_meta.get('raw_rows_after_header', len(voice)):,}</li>
  </ul>
</div>
""",
                unsafe_allow_html=True,
            )

    if isinstance(pages, pd.DataFrame) and {"Query ID", "URL", "Rank Position"}.issubset(pages.columns):
        st.markdown(
            """
<div class="ads-glass" style="padding: 1.0rem 1.25rem; margin-top: 0.75rem; margin-bottom: 0.5rem;">
  <div style="font-family: Manrope, Inter, sans-serif; font-weight: 800; font-size: 1.02rem;">2) Query-to-Page Retrieval Quality</div>
</div>
""",
            unsafe_allow_html=True,
        )
        rank_values = pd.to_numeric(pages["Rank Position"], errors="coerce").dropna()
        urls_per_query = pages.groupby("Query ID")["URL"].nunique().sort_values(ascending=False).head(12)

        c_left, c_right = st.columns(2)
        with c_left:
            if len(rank_values):
                fig = px.histogram(
                    x=rank_values,
                    nbins=20,
                    title="Rank Position Distribution (Pages vs Queries)",
                    labels={"x": "Rank Position", "y": "Count"},
                    color_discrete_sequence=[ADS_TOKENS["tertiary"]],
                )
                apply_plotly_ads_theme(fig)
                st.plotly_chart(fig, use_container_width=True)
        with c_right:
            if not urls_per_query.empty:
                fig = px.bar(
                    x=urls_per_query.index.astype(str),
                    y=urls_per_query.values,
                    title="Top Query Groups by URL Count",
                    labels={"x": "Query ID", "y": "Unique URLs"},
                    color_discrete_sequence=[ADS_TOKENS["primary"]],
                )
                fig.update_layout(showlegend=False)
                apply_plotly_ads_theme(fig)
                st.plotly_chart(fig, use_container_width=True)

            st.caption(
                f"Header row detected at Excel row {pages_meta.get('header_row', 0) + 1}; "
                f"noise rows skipped: {pages_meta.get('skipped_noise_rows', 0):,}."
            )

    if isinstance(merged, pd.DataFrame):
        st.markdown(
            """
<div class="ads-glass" style="padding: 1.0rem 1.25rem; margin-top: 0.75rem; margin-bottom: 0.5rem;">
  <div style="font-family: Manrope, Inter, sans-serif; font-weight: 800; font-size: 1.02rem;">3) SERP Evidence from Merged Dataset</div>
</div>
""",
            unsafe_allow_html=True,
        )
        snippet_col = _find_column_with_tokens(merged, ["snippet", "type"])
        rank_col = _find_column_with_tokens(merged, ["rank", "position"])
        https_col = _find_column_with_tokens(merged, ["http", "https"])

        c_left, c_right = st.columns(2)
        with c_left:
            if snippet_col:
                snippet_counts = merged[snippet_col].fillna("Unknown").astype(str).value_counts().head(10)
                fig = px.bar(
                    x=snippet_counts.index,
                    y=snippet_counts.values,
                    title="Snippet-Type Mix",
                    labels={"x": "Snippet Type", "y": "Count"},
                    color_discrete_sequence=[ADS_TOKENS["primary_container"]],
                )
                fig.update_layout(showlegend=False)
                apply_plotly_ads_theme(fig)
                st.plotly_chart(fig, use_container_width=True)

        with c_right:
            if snippet_col and rank_col:
                merged_rank = pd.to_numeric(merged[rank_col], errors="coerce")
                snippet_rank_df = merged[[snippet_col]].copy()
                snippet_rank_df["Rank Position"] = merged_rank
                snippet_rank_df = snippet_rank_df.dropna().rename(columns={snippet_col: "Snippet Type"})
                if len(snippet_rank_df):
                    fig = px.box(
                        snippet_rank_df,
                        x="Snippet Type",
                        y="Rank Position",
                        title="Rank Spread by Snippet Type",
                        color_discrete_sequence=[ADS_TOKENS["tertiary"]],
                    )
                    apply_plotly_ads_theme(fig)
                    st.plotly_chart(fig, use_container_width=True)

            if https_col:
                https_share = _https_share_percent(merged[https_col])
                if https_share is not None:
                    st.caption(f"Estimated HTTPS share in merged rows: {https_share:.1f}%")

            st.caption(
                f"Merged file parsing: usable URL rows {merged_meta.get('usable_rows', len(merged)):,}, "
                f"dropped non-URL rows {merged_meta.get('dropped_non_url_rows', 0):,}."
            )

    if isinstance(merged_processed, pd.DataFrame):
        st.markdown(
            """
<div class="ads-glass" style="padding: 1.0rem 1.25rem; margin-top: 0.75rem; margin-bottom: 0.5rem;">
  <div style="font-family: Manrope, Inter, sans-serif; font-weight: 800; font-size: 1.02rem;">4) Processed CSV Signal Impact Scan</div>
  <div class="ads-muted" style="margin-top:0.25rem; font-size: 0.85rem;">Correlation view only (association, not causal proof).</div>
</div>
""",
            unsafe_allow_html=True,
        )
        processed_rank_col = _find_column_with_tokens(merged_processed, ["rank", "position"])
        if processed_rank_col and processed_rank_col in merged_processed.columns:
            numeric_df = merged_processed.select_dtypes(include=[np.number])
            if processed_rank_col in numeric_df.columns:
                corr = numeric_df.corr(method="spearman")[processed_rank_col].drop(labels=[processed_rank_col], errors="ignore").dropna()
                corr = corr.reindex(corr.abs().sort_values(ascending=False).index).head(12)
                if len(corr):
                    corr_df = pd.DataFrame({"Feature": corr.index.astype(str), "Correlation": corr.values})
                    fig = px.bar(
                        corr_df,
                        x="Feature",
                        y="Correlation",
                        title="Top Spearman Correlations vs Rank Position",
                        color="Correlation",
                        color_continuous_scale=[
                            [0.0, "#ffb4ab"],
                            [0.5, ADS_TOKENS["primary_container"]],
                            [1.0, ADS_TOKENS["tertiary"]],
                        ],
                    )
                    fig.update_layout(showlegend=False)
                    apply_plotly_ads_theme(fig)
                    st.plotly_chart(fig, use_container_width=True)

        st.dataframe(merged_processed.head(20), use_container_width=True, height=320)

    st.markdown(
        """
<div class="ads-glass" style="padding: 1.0rem 1.25rem; margin-top: 0.75rem; margin-bottom: 0.75rem;">
  <div style="font-family: Manrope, Inter, sans-serif; font-weight: 800; font-size: 1.02rem;">Source Snapshots</div>
  <div class="ads-muted" style="margin-top:0.25rem; font-size: 0.85rem;">Raw-data previews for transparency (first 20 rows after cleaning).</div>
</div>
""",
        unsafe_allow_html=True,
    )

    for key, source in sources.items():
        name = source["name"]
        df = source["df"]
        meta = source.get("meta", {})
        rows = int(len(df))
        cols = int(df.shape[1])
        missing_cells = int(df.isna().sum().sum())
        duplicate_rows = int(df.duplicated().sum())

        with st.expander(f"{name} | rows: {rows:,}, cols: {cols}", expanded=False):
            a, b, c, d = st.columns(4)
            with a:
                st.metric("Rows", f"{rows:,}")
            with b:
                st.metric("Columns", cols)
            with c:
                st.metric("Missing Cells", f"{missing_cells:,}")
            with d:
                st.metric("Duplicate Rows", f"{duplicate_rows:,}")
            st.caption(f"Loader metadata: {meta}")
            st.dataframe(df.head(20), use_container_width=True, height=320)


def _get_primary_seo_dataframe(sources: dict) -> Optional[pd.DataFrame]:
    processed = sources.get("merged_processed_csv", {}).get("df") if sources else None
    if isinstance(processed, pd.DataFrame) and not processed.empty:
        return processed

    merged = sources.get("merged_dataset", {}).get("df") if sources else None
    if isinstance(merged, pd.DataFrame) and not merged.empty:
        return merged

    return None


def _compute_case_study_context(sources: Optional[dict]) -> dict:
    if not sources:
        return {}

    ctx = {}

    voice = sources.get("voice_queries", {}).get("df")
    voice_meta = sources.get("voice_queries", {}).get("meta", {})
    pages = sources.get("pages_against_queries", {}).get("df")
    seo_df = _get_primary_seo_dataframe(sources)

    if isinstance(voice, pd.DataFrame) and not voice.empty:
        query_col = voice_meta.get("query_col") or _find_column_with_tokens(voice, ["question"])
        domain_col = voice_meta.get("domain_col") or _find_column_with_tokens(voice, ["domain"])

        if query_col and query_col in voice.columns:
            queries = voice[query_col].astype(str).str.strip()
            queries = queries[(queries != "") & (queries.str.lower() != "nan")]
            if len(queries):
                intent_counts = queries.apply(_extract_query_intent).value_counts()
                near_me_share = float(queries.str.lower().str.contains("near me").mean() * 100)
                avg_query_words = float(queries.str.split().str.len().mean())
                ctx["intent_counts"] = intent_counts
                ctx["near_me_share"] = near_me_share
                ctx["avg_query_words"] = avg_query_words
                ctx["total_voice_queries"] = int(len(queries))

        if domain_col and domain_col in voice.columns:
            ctx["domain_counts"] = voice[domain_col].fillna("Unknown").astype(str).value_counts()

    if isinstance(pages, pd.DataFrame) and {"Query ID", "URL"}.issubset(pages.columns):
        urls_per_query = pages.groupby("Query ID")["URL"].nunique().sort_values(ascending=False)
        ctx["urls_per_query"] = urls_per_query
        ctx["avg_urls_per_query"] = float(urls_per_query.mean()) if len(urls_per_query) else 0.0
        ctx["total_mapped_urls"] = int(pages["URL"].nunique())

    if isinstance(seo_df, pd.DataFrame) and not seo_df.empty:
        ctx["seo_rows"] = int(len(seo_df))

        rank_col = _find_column_with_tokens(seo_df, ["rank", "position"])
        snippet_col = _find_column_with_tokens(seo_df, ["snippet", "type"])
        https_col = _find_column_with_tokens(seo_df, ["http", "https"])
        load_time_col = _find_column_with_tokens(seo_df, ["load", "time"])

        if https_col and https_col in seo_df.columns:
            https_share = _https_share_percent(seo_df[https_col])
            if https_share is not None:
                ctx["https_share"] = https_share

        if rank_col and rank_col in seo_df.columns:
            rank_series = pd.to_numeric(seo_df[rank_col], errors="coerce")
            valid_mask = rank_series.notna()
            rank_valid = rank_series[valid_mask]

            if len(rank_valid):
                q25 = float(rank_valid.quantile(0.25))
                q75 = float(rank_valid.quantile(0.75))
                top_mask = rank_series <= q25
                bottom_mask = rank_series >= q75

                factor_specs = [
                    ("Mobile Speed", ["mobile", "speed"]),
                    ("Desktop Speed", ["desktop", "speed"]),
                    ("Load Time", ["load", "time"]),
                    ("Domain Authority", ["da"]),
                    ("Page Authority", ["pa"]),
                    ("Backlinks", ["backlink"]),
                    ("Traffic", ["traffic"]),
                ]

                rows = []
                for factor_name, tokens in factor_specs:
                    col = _find_column_with_tokens(seo_df, tokens)
                    if not col or col not in seo_df.columns:
                        continue

                    factor_series = pd.to_numeric(seo_df[col], errors="coerce")
                    valid_pair = pd.DataFrame({"rank": rank_series, "factor": factor_series}).dropna()
                    if len(valid_pair) < 25:
                        continue

                    corr_val = float(valid_pair["factor"].corr(valid_pair["rank"], method="spearman"))
                    top_mean = float(factor_series[top_mask].dropna().mean()) if factor_series[top_mask].notna().any() else np.nan
                    bottom_mean = float(factor_series[bottom_mask].dropna().mean()) if factor_series[bottom_mask].notna().any() else np.nan

                    rows.append(
                        {
                            "Factor": factor_name,
                            "Column": col,
                            "SpearmanCorrVsRank": corr_val,
                            "TopQuartileAvg": top_mean,
                            "BottomQuartileAvg": bottom_mean,
                        }
                    )

                if rows:
                    impact_df = pd.DataFrame(rows)
                    impact_df["AbsCorr"] = impact_df["SpearmanCorrVsRank"].abs()
                    impact_df = impact_df.sort_values("AbsCorr", ascending=False).reset_index(drop=True)
                    ctx["factor_impact_df"] = impact_df

                if snippet_col and snippet_col in seo_df.columns:
                    snippet_rank_df = pd.DataFrame(
                        {
                            "Snippet Type": seo_df[snippet_col].astype(str),
                            "Rank Position": rank_series,
                        }
                    ).dropna()
                    if len(snippet_rank_df):
                        ctx["snippet_rank_df"] = snippet_rank_df
                        snippet_median = snippet_rank_df.groupby("Snippet Type")["Rank Position"].median().sort_values()
                        ctx["snippet_median_rank"] = snippet_median

                if load_time_col and load_time_col in seo_df.columns:
                    load_series = pd.to_numeric(seo_df[load_time_col], errors="coerce")
                    top_load = float(load_series[top_mask].dropna().mean()) if load_series[top_mask].notna().any() else np.nan
                    bottom_load = float(load_series[bottom_mask].dropna().mean()) if load_series[bottom_mask].notna().any() else np.nan
                    ctx["top_load_time"] = top_load
                    ctx["bottom_load_time"] = bottom_load

    return ctx


def _build_evidence_actions(case_ctx: dict) -> tuple[list[str], list[str]]:
    priority = []
    technical = []

    impact_df = case_ctx.get("factor_impact_df")
    if isinstance(impact_df, pd.DataFrame) and not impact_df.empty:
        for _, row in impact_df.head(6).iterrows():
            factor = row["Factor"]
            corr = float(row["SpearmanCorrVsRank"])
            if factor == "Load Time" and corr > 0.05:
                priority.append(
                    f"Improve page load time: higher load time is associated with worse rank positions (Spearman {corr:+.2f})."
                )
            elif factor in {"Mobile Speed", "Desktop Speed"} and corr < -0.05:
                priority.append(
                    f"Push {factor.lower()} optimization: stronger speed scores are associated with better ranks (Spearman {corr:+.2f})."
                )
            elif factor in {"Backlinks", "Domain Authority", "Page Authority"} and corr < -0.05:
                technical.append(
                    f"Strengthen authority signals ({factor}): higher values are associated with better ranking positions (Spearman {corr:+.2f})."
                )

    https_share = case_ctx.get("https_share")
    if isinstance(https_share, (int, float)):
        if https_share < 95:
            technical.append(
                f"Increase HTTPS coverage (current estimated share: {https_share:.1f}%) to reduce trust/security friction in SERP eligibility."
            )
        else:
            technical.append(
                f"Maintain HTTPS baseline (estimated share: {https_share:.1f}%) and focus on performance/content levers for incremental gains."
            )

    near_me_share = case_ctx.get("near_me_share")
    if isinstance(near_me_share, (int, float)) and near_me_share > 0:
        priority.append(
            f"Local intent exists in the query set (near-me share: {near_me_share:.1f}%): prioritize local landing pages, GBP signals, and citations."
        )

    snippet_median = case_ctx.get("snippet_median_rank")
    if isinstance(snippet_median, pd.Series) and len(snippet_median):
        best_snippet = str(snippet_median.index[0])
        best_median = float(snippet_median.iloc[0])
        technical.append(
            f"Best observed snippet segment: '{best_snippet}' (median rank {best_median:.1f}); align content structure/schema with this pattern."
        )

    if not priority:
        priority.append("Prioritize speed, authority, and intent-aligned content because these remain the strongest controllable SEO levers in the observed data.")
    if not technical:
        technical.append("Implement schema, Core Web Vitals monitoring, and internal-link architecture audits to improve discoverability and snippet readiness.")

    return priority[:6], technical[:6]

@st.cache_data
def preprocess_data(df):
    """Preprocess the data for ML models"""
    df_processed = df.copy()
    
    # Handle missing values
    numerical_features = df_processed.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = df_processed.select_dtypes(include=['object']).columns.tolist()
    
    if 'class' in numerical_features:
        numerical_features.remove('class')
    if 'class' in categorical_features:
        categorical_features.remove('class')
    
    # Fill missing values
    for col in numerical_features:
        if df_processed[col].isnull().any():
            df_processed[col].fillna(df_processed[col].median(), inplace=True)
    
    for col in categorical_features:
        if df_processed[col].isnull().any():
            mode_val = df_processed[col].mode()[0] if len(df_processed[col].mode()) > 0 else 'Unknown'
            df_processed[col].fillna(mode_val, inplace=True)
    
    # Encode categorical features
    label_encoders = {}
    for col in categorical_features:
        if col != 'class':
            le = LabelEncoder()
            df_processed[col] = le.fit_transform(df_processed[col].astype(str))
            label_encoders[col] = le
    
    return df_processed, label_encoders

@st.cache_data
def train_models(df_processed):
    """Train ML models and return results"""
    target_col = 'class'
    X = df_processed.drop(target_col, axis=1)
    y = df_processed[target_col]
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=X.columns)
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Define models
    models = {
        'Random Forest': RandomForestClassifier(
            n_estimators=100, max_depth=10, random_state=42, n_jobs=-1
        ),
        'SVM': SVC(
            kernel='rbf', C=1.0, probability=True, random_state=42
        ),
        'Logistic Regression': LogisticRegression(
            multi_class='ovr', solver='liblinear', max_iter=1000, random_state=42
        )
    }
    
    # Train models
    results = {}
    trained_models = {}
    
    for name, model in models.items():
        start_time = time.time()
        model.fit(X_train, y_train)
        training_time = time.time() - start_time
        
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        results[name] = {
            'accuracy': accuracy,
            'training_time': training_time,
            'predictions': y_pred,
            'model': model
        }
        trained_models[name] = model
    
    return results, trained_models, X_train, X_test, y_train, y_test, X.columns

def main():
    # Load data
    df, data_path, data_label = load_data()
    if df is None:
        return

    # Preprocess + train once per rerun (cached)
    with st.spinner("Preprocessing data and training models..."):
        df_processed, label_encoders = preprocess_data(df)
        results, trained_models, X_train, X_test, y_train, y_test, feature_columns = train_models(df_processed)
        supporting_sources, source_errors = load_supporting_datasets()

    render_topbar()

    tabs = st.tabs(["Overview", "Models", "Features", "Diagnostics", "Actions"])
    with tabs[0]:
        dataset_overview_page(
            df,
            data_path=data_path,
            data_label=data_label,
            supporting_sources=supporting_sources,
            source_errors=source_errors,
        )
    with tabs[1]:
        model_performance_page(results, supporting_sources=supporting_sources)
    with tabs[2]:
        feature_importance_page(trained_models, feature_columns, supporting_sources=supporting_sources)
    with tabs[3]:
        detailed_analysis_page(results, y_test, supporting_sources=supporting_sources)
    with tabs[4]:
        seo_insights_page(trained_models, feature_columns, results, supporting_sources=supporting_sources)

def dataset_overview_page(
    df: pd.DataFrame,
    data_path: str | None = None,
    data_label: str | None = None,
    supporting_sources: Optional[dict] = None,
    source_errors: Optional[dict] = None,
):
    missing_total = int(df.isnull().sum().sum())
    completeness = (
        (df.shape[0] * df.shape[1] - missing_total) / (df.shape[0] * df.shape[1]) * 100
        if (df.shape[0] * df.shape[1]) > 0
        else 0.0
    )

    status_html = (
        "<div class=\"ads-status\">No missing values detected</div>"
        if missing_total == 0
        else f"<div class=\"ads-status ads-status--warn\">Missing values detected: {missing_total}</div>"
    )

    st.markdown(
        f"""
<div style="display:flex; justify-content: space-between; align-items: flex-end; gap: 1rem; margin-bottom: 1.25rem;">
    <div>
        <div class="ads-h1">Overview</div>
        <div class="ads-subtitle">Executive Data Command • Dataset Overview</div>
    </div>
    {status_html}
</div>
""",
        unsafe_allow_html=True,
    )

    source_line = ""
    if data_path and data_label:
        source_line = (
            f"<span class=\"ads-muted\">Source:</span> "
            f"<span style=\"font-family: Space Grotesk, Inter, sans-serif; font-weight: 800;\">{data_label}</span> "
            f"<span class=\"ads-muted\">({data_path})</span>"
        )

    prep_line = ""
    if Path("df_merged_cleaned_processed.csv").exists():
        prep_line = (
            "<span class=\"ads-muted\">Prep artifact:</span> "
            "<span style=\"font-family: Space Grotesk, Inter, sans-serif; font-weight: 800;\">df_merged_cleaned_processed.csv</span> "
            "<span class=\"ads-muted\">(merged/cleaned upstream in the notebook)</span>"
        )

    st.markdown(
        f"""
<div class="ads-glass" style="padding: 1.0rem 1.25rem; margin-bottom: 0.85rem;">
    <div style="font-family: Manrope, Inter, sans-serif; font-weight: 900; font-size: 1.05rem;">How this dataset is used</div>
    <div class="ads-muted" style="margin-top: 0.35rem; font-size: 0.90rem; line-height: 1.7;">
        Model training consumes the labeled dataset; supporting source files are analyzed separately below for data-audit traceability. This keeps the ML pipeline stable while still validating upstream data quality.
    </div>
    <div style="margin-top: 0.75rem; display:flex; flex-wrap: wrap; gap: 0.85rem; align-items:center;">
        <div class="ads-muted" style="font-size: 0.85rem;">{source_line}</div>
        <div class="ads-muted" style="font-size: 0.85rem;">{prep_line}</div>
    </div>
    <div style="margin-top: 0.75rem;" class="ads-muted">
        <ul class="ads-list">
            <li><b>Target:</b> the <span style="font-family: Space Grotesk, Inter, sans-serif; font-weight: 800;">class</span> column (A–T ranking tiers).</li>
            <li><b>Merging/cleaning:</b> performed upstream in <span style="font-family: Space Grotesk, Inter, sans-serif; font-weight: 800;">SEO_Voice_Search_Classification_Clean.ipynb</span>, then exported as curated CSV artifacts.</li>
            <li><b>Missing values:</b> filled during preprocessing (median for numeric, mode for categorical) so models train consistently without dropping rows.</li>
            <li><b>Encoding:</b> categorical fields are label-encoded; features are standardized before training.</li>
            <li><b>Training:</b> split 80/20 with stratification to preserve class balance.</li>
        </ul>
    </div>
</div>
""",
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Total Samples", f"{df.shape[0]:,}", supporting="Webpages analyzed", accent="primary")
    with c2:
        kpi_card("Features", f"{df.shape[1] - 1}", supporting="Dimensions", accent="primary")
    with c3:
        kpi_card("Classes", f"{df['class'].nunique()}", supporting="(A–T)", accent="primary")
    with c4:
        kpi_card("Completeness", f"{completeness:.1f}%", supporting="Integrity", accent="tertiary")

    left, right = st.columns([4, 8])
    with left:
        st.markdown(
            """
<div class="ads-glass" style="padding: 1.25rem 1.25rem;">
  <div style="font-family: Manrope, Inter, sans-serif; font-weight: 800; font-size: 1.15rem; margin-bottom: 0.75rem;">Class Hierarchy</div>
  <div class="ads-muted" style="font-size: 0.90rem; line-height: 1.6; margin-bottom: 0.90rem;">
    The dataset uses a 20-tier classification protocol (A–T). <span style="color: var(--ads-primary); font-weight: 700;">A</span> represents peak performance and <span style="color: var(--ads-tertiary); font-weight: 700;">T</span> represents the baseline tier.
  </div>
  <div style="display:flex; flex-direction:column; gap:0.50rem;">
    <div class="ads-card" style="padding: 0.75rem 0.90rem; background: var(--ads-surface);">
      <div style="display:flex; justify-content: space-between; align-items:center;">
        <div style="font-family: Space Grotesk, Inter, sans-serif; font-weight: 800; color: var(--ads-primary);">Class A</div>
        <div class="ads-muted" style="font-size: 0.75rem; font-family: Space Grotesk, Inter, sans-serif;">Top Performance</div>
      </div>
    </div>
    <div class="ads-card" style="padding: 0.75rem 0.90rem; background: rgba(19,19,19,0.55);">
      <div style="display:flex; justify-content: space-between; align-items:center;">
        <div style="font-family: Space Grotesk, Inter, sans-serif; font-weight: 800; color: rgba(148, 163, 184, 0.85);">Class K</div>
        <div class="ads-muted" style="font-size: 0.75rem; font-family: Space Grotesk, Inter, sans-serif;">Median Tier</div>
      </div>
    </div>
    <div class="ads-card" style="padding: 0.75rem 0.90rem; background: rgba(19,19,19,0.35);">
      <div style="display:flex; justify-content: space-between; align-items:center;">
        <div style="font-family: Space Grotesk, Inter, sans-serif; font-weight: 800; color: rgba(152, 218, 39, 0.85);">Class T</div>
        <div class="ads-muted" style="font-size: 0.75rem; font-family: Space Grotesk, Inter, sans-serif;">Bottom Baseline</div>
      </div>
    </div>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )

    class_counts = df["class"].value_counts().sort_index()
    with right:
        r1, r2 = st.columns(2)
        with r1:
            fig = px.bar(
                x=class_counts.index,
                y=class_counts.values,
                labels={"x": "Class", "y": "Count"},
                title="Class Distribution",
                color_discrete_sequence=[ADS_TOKENS["primary_container"]],
            )
            fig.update_layout(showlegend=False)
            apply_plotly_ads_theme(fig)
            st.plotly_chart(fig, use_container_width=True)
        with r2:
            fig = px.pie(
                values=class_counts.values,
                names=class_counts.index,
                title="Percentage Share",
                color_discrete_sequence=[ADS_TOKENS["primary"], ADS_TOKENS["tertiary"], ADS_TOKENS["primary_container"]],
            )
            fig.update_traces(textposition="inside", textinfo="percent")
            apply_plotly_ads_theme(fig)
            st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        """
<div class="ads-glass" style="padding: 1.0rem 1.25rem; margin-top: 0.75rem; margin-bottom: 0.75rem;">
    <div style="font-family: Manrope, Inter, sans-serif; font-weight: 800; font-size: 1.05rem;">Dataset Preview (Full, Scrollable)</div>
    <div class="ads-muted" style="margin-top:0.25rem; font-size: 0.85rem;">Scroll inside the table to view all rows and columns. Missing values (if any) are highlighted in muted red.</div>
</div>
""",
        unsafe_allow_html=True,
    )

    show_height = 520
    if missing_total > 0:
        st.dataframe(style_missing_values(df), use_container_width=True, height=show_height)
    else:
        st.dataframe(df, use_container_width=True, height=show_height)

    if missing_total > 0:
        missing_data = df.isnull().sum()
        missing_df = pd.DataFrame(
            {
                "Column": missing_data.index,
                "Missing Count": missing_data.values,
                "Percentage": (missing_data.values / len(df)) * 100,
            }
        )
        missing_df = missing_df[missing_df["Missing Count"] > 0].sort_values("Missing Count", ascending=False)
        st.markdown(
            """
<div class="ads-glass" style="padding: 1.0rem 1.25rem; margin-top: 1.0rem; margin-bottom: 0.75rem;">
  <div style="font-family: Manrope, Inter, sans-serif; font-weight: 800; font-size: 1.05rem;">Data Quality Exceptions</div>
  <div class="ads-muted" style="margin-top:0.25rem; font-size: 0.85rem;">Columns with missing values are listed below.</div>
</div>
""",
            unsafe_allow_html=True,
        )
        st.dataframe(missing_df, use_container_width=True)

    render_supporting_dataset_analysis(supporting_sources or {}, source_errors or {})

def model_performance_page(results, supporting_sources: Optional[dict] = None):
    case_ctx = _compute_case_study_context(supporting_sources)

    model_names = list(results.keys())
    accuracies = [results[name]["accuracy"] for name in model_names]
    training_times = [results[name]["training_time"] for name in model_names]

    champion_name, champion_metrics = max(results.items(), key=lambda x: x[1]["accuracy"])
    champion_acc = champion_metrics["accuracy"]

    st.markdown(
        """
<div style="margin-bottom: 1.25rem;">
    <div class="ads-h1">Models</div>
    <div class="ads-subtitle">Algorithm Battleground • Model Performance</div>
</div>
""",
        unsafe_allow_html=True,
    )

    hero, quick = st.columns([8, 4])
    with hero:
        st.markdown(
            f"""
<div class="ads-card" style="padding: 1.5rem 1.6rem; position: relative; overflow: hidden;">
  <div style="position:absolute; inset:0; background: radial-gradient(circle at 20% 20%, rgba(152,218,39,0.14), transparent 55%); opacity: 0.9;"></div>
  <div style="position:relative; display:flex; justify-content: space-between; align-items:flex-end; gap:1.25rem; flex-wrap: wrap;">
    <div style="max-width: 60ch;">
      <div style="display:inline-flex; align-items:center; gap:0.5rem; padding: 0.25rem 0.6rem; border-radius: 999px; border: 1px solid rgba(152,218,39,0.25); background: rgba(152,218,39,0.12); color: var(--ads-tertiary); font-family: Space Grotesk, Inter, sans-serif; font-size: 0.75rem; font-weight: 800; letter-spacing: 0.06em; text-transform: uppercase;">Current Champion</div>
      <div style="font-family: Manrope, Inter, sans-serif; font-weight: 900; font-size: 2.7rem; margin-top: 0.65rem;">{champion_name}</div>
      <div class="ads-muted" style="font-size: 0.95rem; line-height: 1.6; margin-top: 0.35rem;">Top validation accuracy across the evaluated traditional ML baselines.</div>
    </div>
    <div style="text-align:right;">
      <div style="font-family: Space Grotesk, Inter, sans-serif; font-weight: 900; font-size: 3.2rem; color: var(--ads-tertiary); line-height: 1;">{champion_acc*100:.1f}<span style="font-size: 1.6rem;">%</span></div>
      <div class="ads-muted" style="font-family: Space Grotesk, Inter, sans-serif; font-size: 0.70rem; letter-spacing: 0.22em; text-transform: uppercase; margin-top: 0.4rem;">Validation Accuracy</div>
    </div>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )

    with quick:
        avg_train = float(np.mean(training_times)) if len(training_times) else 0.0
        kpi_card("Avg Training Time", f"{avg_train:.2f}s", supporting="Across candidates", accent="primary")
        st.write("")
        complexity = "Balanced" if len(model_names) >= 3 else "Baseline"
        kpi_card("Model Complexity", complexity, supporting="Bias–variance posture", accent="primary")

    left, right = st.columns(2)
    with left:
        fig = px.bar(
            x=model_names,
            y=accuracies,
            title="Accuracy Distribution",
            labels={"x": "Model", "y": "Accuracy"},
            color_discrete_sequence=[ADS_TOKENS["tertiary"], ADS_TOKENS["primary_container"], ADS_TOKENS["primary"]],
        )
        fig.update_layout(showlegend=False, yaxis=dict(range=[0, 1]))
        apply_plotly_ads_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

    with right:
        fig = px.bar(
            x=model_names,
            y=training_times,
            title="Training Time",
            labels={"x": "Model", "y": "Seconds"},
            color_discrete_sequence=[ADS_TOKENS["primary_container"]],
        )
        fig.update_layout(showlegend=False)
        apply_plotly_ads_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

    max_acc = max(accuracies) if accuracies else 1
    max_time = max(training_times) if training_times else 1
    fig = go.Figure()
    for name in model_names:
        acc_norm = results[name]["accuracy"] / max_acc
        time_norm = 1 - (results[name]["training_time"] / max_time) if max_time else 0
        fig.add_trace(
            go.Scatterpolar(
                r=[acc_norm, time_norm, (acc_norm + time_norm) / 2],
                theta=["Accuracy", "Speed", "Overall"],
                fill="toself",
                name=name,
            )
        )

    fig.update_layout(
        title="Performance Radar",
        polar=dict(radialaxis=dict(visible=True, range=[0, 1], gridcolor="rgba(255,255,255,0.06)")),
        showlegend=True,
        height=520,
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color=ADS_TOKENS["on_surface"]),
    )
    st.plotly_chart(fig, use_container_width=True)

    if case_ctx:
        st.markdown(
            """
<div class="ads-glass" style="padding: 1.0rem 1.25rem; margin-top: 0.75rem; margin-bottom: 0.5rem;">
  <div style="font-family: Manrope, Inter, sans-serif; font-weight: 800; font-size: 1.05rem;">Cross-Dataset SEO Context for Model Results</div>
  <div class="ads-muted" style="margin-top:0.25rem; font-size: 0.85rem;">Model metrics above are interpreted against live query/SERP evidence from the other project datasets.</div>
</div>
""",
            unsafe_allow_html=True,
        )

        c1, c2, c3 = st.columns(3)
        with c1:
            kpi_card(
                "Voice Queries",
                f"{int(case_ctx.get('total_voice_queries', 0)):,}",
                supporting="Parsed from voice query list",
                accent="primary",
            )
        with c2:
            kpi_card(
                "Mapped URLs / Query",
                f"{float(case_ctx.get('avg_urls_per_query', 0.0)):.1f}",
                supporting="From pages-against-queries",
                accent="tertiary",
            )
        with c3:
            kpi_card(
                "SERP Evidence Rows",
                f"{int(case_ctx.get('seo_rows', 0)):,}",
                supporting="Merged dataset rows",
                accent="primary",
            )

        snippet_median = case_ctx.get("snippet_median_rank")
        if isinstance(snippet_median, pd.Series) and len(snippet_median):
            fig = px.bar(
                x=snippet_median.index.astype(str),
                y=snippet_median.values,
                labels={"x": "Snippet Type", "y": "Median Rank Position"},
                title="Median Rank Position by Snippet Type",
                color_discrete_sequence=[ADS_TOKENS["primary_container"]],
            )
            fig.update_layout(showlegend=False)
            apply_plotly_ads_theme(fig)
            st.plotly_chart(fig, use_container_width=True)

def feature_importance_page(trained_models, feature_columns, supporting_sources: Optional[dict] = None):
    case_ctx = _compute_case_study_context(supporting_sources)

    st.markdown(
        """
<div style="margin-bottom: 1.25rem;">
    <div class="ads-h1">Features</div>
    <div class="ads-subtitle">The Feature Engine • Feature Importance</div>
</div>
""",
        unsafe_allow_html=True,
    )
    
    if 'Random Forest' not in trained_models:
        st.error("Random Forest model not available for feature importance analysis.")
        return
    
    rf_model = trained_models['Random Forest']
    importances = rf_model.feature_importances_
    
    # Create feature importance dataframe
    feature_importance_df = pd.DataFrame({
        'Feature': feature_columns,
        'Importance': importances
    }).sort_values('Importance', ascending=False)
    
    # Top metrics row
    col1, col2, col3 = st.columns(3)
    with col1:
        kpi_card(
            "Top 1 Feature",
            str(feature_importance_df.iloc[0]["Feature"]),
            supporting=f"{feature_importance_df.iloc[0]['Importance']:.3f} significance",
            accent="primary",
        )
    with col2:
        top_5_importance = float(feature_importance_df.head(5)["Importance"].sum())
        kpi_card("Top 5 Impact", f"{top_5_importance*100:.1f}%", supporting="Cumulative weight", accent="primary")
    with col3:
        high_impact_count = int((feature_importance_df["Importance"] > 0.05).sum())
        kpi_card("High Impact Features", f"{high_impact_count}", supporting="Above 0.05 importance", accent="tertiary")
    
    col1, col2 = st.columns([7, 5])
    with col1:
        top_15_features = feature_importance_df.head(15)
        fig = px.bar(
            top_15_features,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Predictive Weight Distribution",
            color_discrete_sequence=[ADS_TOKENS["primary_container"]],
        )
        fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=560)
        apply_plotly_ads_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown(
            """
<div class="ads-glass" style="padding: 1.0rem 1.25rem; margin-bottom: 0.75rem;">
  <div style="font-family: Manrope, Inter, sans-serif; font-weight: 800; font-size: 1.05rem;">Top 10 Drivers</div>
  <div class="ads-muted" style="margin-top:0.25rem; font-size: 0.85rem;">Highest-ranked features by importance.</div>
</div>
""",
            unsafe_allow_html=True,
        )
        top_10 = feature_importance_df.head(10).reset_index(drop=True)
        for idx, row in top_10.iterrows():
            feature = row["Feature"]
            full_name = get_feature_full_name(feature)
            st.markdown(
                f"""
<div class="ads-card" style="padding: 0.85rem 0.95rem; margin-bottom: 0.55rem; background: rgba(32,31,31,0.70);">
  <div style="display:flex; justify-content: space-between; align-items:flex-start; gap: 0.75rem;">
    <div>
      <div style="font-family: Space Grotesk, Inter, sans-serif; font-weight: 800; color: var(--ads-primary);">#{idx+1} {feature}</div>
      <div class="ads-muted" style="font-size: 0.80rem; line-height: 1.4; margin-top: 0.15rem;">{full_name}</div>
    </div>
    <div style="font-family: Space Grotesk, Inter, sans-serif; font-weight: 900; color: rgba(148, 163, 184, 0.85);">{row['Importance']:.3f}</div>
  </div>
</div>
""",
                unsafe_allow_html=True,
            )
    
    fig = px.histogram(
        feature_importance_df,
        x="Importance",
        nbins=20,
        title="Importance Distribution",
        labels={"count": "Features", "Importance": "Importance"},
        color_discrete_sequence=[ADS_TOKENS["primary_container"]],
    )
    apply_plotly_ads_theme(fig)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        """
<div class="ads-glass" style="padding: 1.0rem 1.25rem; margin-top: 0.75rem; margin-bottom: 0.5rem;">
  <div style="font-family: Manrope, Inter, sans-serif; font-weight: 800; font-size: 1.05rem;">Interactive Feature Explorer</div>
  <div class="ads-muted" style="margin-top:0.25rem; font-size: 0.85rem;">Adjust the threshold to focus on the highest-impact SEO drivers.</div>
</div>
""",
        unsafe_allow_html=True,
    )
    min_importance = st.slider("Minimum Importance Threshold", 0.0, 0.10, 0.01, 0.005)
    filtered_features = feature_importance_df[feature_importance_df["Importance"] >= min_importance]
    st.caption(
        f"Selected {len(filtered_features)} / {len(feature_importance_df)} features at threshold {min_importance:.3f}."
    )
    st.dataframe(filtered_features, use_container_width=True)

    impact_df = case_ctx.get("factor_impact_df") if case_ctx else None
    if isinstance(impact_df, pd.DataFrame) and not impact_df.empty:
        st.markdown(
            """
<div class="ads-glass" style="padding: 1.0rem 1.25rem; margin-top: 0.9rem; margin-bottom: 0.5rem;">
  <div style="font-family: Manrope, Inter, sans-serif; font-weight: 800; font-size: 1.05rem;">Observed SEO Factor Impact in Merged Data</div>
  <div class="ads-muted" style="margin-top:0.25rem; font-size: 0.85rem;">Spearman correlation is computed against rank position (lower rank position is better). Negative correlation generally means better ranking as factor increases.</div>
</div>
""",
            unsafe_allow_html=True,
        )

        top_impacts = impact_df.head(10).copy()
        fig = px.bar(
            top_impacts,
            x="Factor",
            y="SpearmanCorrVsRank",
            color="SpearmanCorrVsRank",
            title="Top Cross-Dataset Rank Associations",
            color_continuous_scale=[
                [0.0, "#ffb4ab"],
                [0.5, ADS_TOKENS["primary_container"]],
                [1.0, ADS_TOKENS["tertiary"]],
            ],
        )
        apply_plotly_ads_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

        display_df = top_impacts[["Factor", "Column", "SpearmanCorrVsRank", "TopQuartileAvg", "BottomQuartileAvg"]].copy()
        display_df = display_df.rename(
            columns={
                "SpearmanCorrVsRank": "Spearman vs Rank",
                "TopQuartileAvg": "Top-Quartile Avg (Better Rank)",
                "BottomQuartileAvg": "Bottom-Quartile Avg (Worse Rank)",
            }
        )
        st.dataframe(display_df.round(4), use_container_width=True)

def detailed_analysis_page(results, y_test, supporting_sources: Optional[dict] = None):
    case_ctx = _compute_case_study_context(supporting_sources)

    header_left, header_right = st.columns([8, 4])
    with header_left:
        st.markdown(
            """
<div style="margin-bottom: 0.5rem;">
    <div class="ads-h1">Diagnostics</div>
    <div class="ads-subtitle">Deep-Dive Diagnostics • Detailed Analysis</div>
</div>
""",
            unsafe_allow_html=True,
        )
    with header_right:
        model_choice = st.selectbox("Model", list(results.keys()))
    
    if model_choice not in results:
        st.error("Model not found!")
        return
    
    model_results = results[model_choice]
    y_pred = model_results['predictions']
    
    col1, col2 = st.columns([6, 6])
    with col1:
        accuracy = float(model_results["accuracy"])
        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=accuracy * 100,
                domain={"x": [0, 1], "y": [0, 1]},
                title={"text": "Accuracy (%)"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": ADS_TOKENS["primary_container"]},
                    "bgcolor": "rgba(0,0,0,0)",
                    "borderwidth": 0,
                    "steps": [
                        {"range": [0, 50], "color": "rgba(255,255,255,0.06)"},
                        {"range": [50, 80], "color": "rgba(173,198,255,0.12)"},
                        {"range": [80, 100], "color": "rgba(152,218,39,0.14)"},
                    ],
                },
                number={"font": {"family": "Space Grotesk", "color": ADS_TOKENS["on_surface"]}},
            )
        )
        fig.update_layout(
            title=f"{model_choice} — Diagnostic Gauge",
            height=320,
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter", color=ADS_TOKENS["on_surface"]),
            margin=dict(l=24, r=24, t=50, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        report = classification_report(y_test, y_pred, output_dict=True)
        report_df = pd.DataFrame(report).transpose().round(3)
        st.markdown(
            """
<div class="ads-glass" style="padding: 1.0rem 1.25rem; margin-bottom: 0.75rem;">
  <div style="font-family: Manrope, Inter, sans-serif; font-weight: 800; font-size: 1.05rem;">Classification Report</div>
</div>
""",
            unsafe_allow_html=True,
        )
        st.dataframe(report_df, use_container_width=True)
    
    st.markdown(
        """
<div class="ads-glass" style="padding: 1.0rem 1.25rem; margin-top: 0.75rem; margin-bottom: 0.75rem;">
  <div style="font-family: Manrope, Inter, sans-serif; font-weight: 800; font-size: 1.05rem;">Confusion Matrix</div>
</div>
""",
        unsafe_allow_html=True,
    )
    cm = confusion_matrix(y_test, y_pred)
    classes = sorted(y_test.unique())
    fig = px.imshow(
        cm,
        labels=dict(x="Predicted", y="Actual", color="Count"),
        x=classes,
        y=classes,
        title=f"{model_choice} — Confusion Matrix",
        color_continuous_scale=[
            [0.0, "rgba(255,255,255,0.04)"],
            [0.5, ADS_TOKENS["primary_container"]],
            [1.0, ADS_TOKENS["primary"]],
        ],
    )
    fig.update_layout(height=520)
    apply_plotly_ads_theme(fig)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        """
<div class="ads-glass" style="padding: 1.0rem 1.25rem; margin-top: 0.75rem; margin-bottom: 0.75rem;">
  <div style="font-family: Manrope, Inter, sans-serif; font-weight: 800; font-size: 1.05rem;">Per-Class Performance</div>
</div>
""",
        unsafe_allow_html=True,
    )
    class_accuracy = cm.diagonal() / cm.sum(axis=1)
    class_names = classes
    
    class_perf_df = pd.DataFrame({
        'Class': class_names,
        'Accuracy': class_accuracy,
        'Support': cm.sum(axis=1)
    })
    
    fig = px.bar(
        class_perf_df,
        x='Class',
        y='Accuracy',
        title="Per-Class Accuracy",
        color='Accuracy',
        color_continuous_scale=[
            [0.0, "#ffb4ab"],
            [0.6, ADS_TOKENS["primary_container"]],
            [1.0, ADS_TOKENS["tertiary"]],
        ]
    )
    fig.update_layout(height=420)
    apply_plotly_ads_theme(fig)
    st.plotly_chart(fig, use_container_width=True)
    
    # Performance insights
    best_class = class_names[np.argmax(class_accuracy)]
    worst_class = class_names[np.argmin(class_accuracy)]

    st.markdown(
        f"""
<div class="ads-glass" style="padding: 1.0rem 1.25rem;">
    <div style="font-family: Manrope, Inter, sans-serif; font-weight: 800; font-size: 1.05rem; margin-bottom: 0.35rem;">Performance Insights</div>
    <div class="ads-muted" style="font-size: 0.90rem; line-height: 1.7;">
        Best class: <span style="color: var(--ads-tertiary); font-weight: 800;">{best_class}</span> ({class_accuracy.max():.1%}) ·
        Most challenging: <span style="color: var(--ads-primary); font-weight: 800;">{worst_class}</span> ({class_accuracy.min():.1%}) ·
        Mean: {class_accuracy.mean():.1%} (±{class_accuracy.std():.1%})
    </div>
</div>
""",
        unsafe_allow_html=True,
    )

    if case_ctx:
        st.markdown(
            """
<div class="ads-glass" style="padding: 1.0rem 1.25rem; margin-top: 0.75rem; margin-bottom: 0.5rem;">
  <div style="font-family: Manrope, Inter, sans-serif; font-weight: 800; font-size: 1.05rem;">SERP Segment Diagnostics (Cross-Dataset)</div>
  <div class="ads-muted" style="margin-top:0.25rem; font-size: 0.85rem;">These diagnostics come from merged SERP datasets and help explain external SEO conditions around the model outcomes.</div>
</div>
""",
            unsafe_allow_html=True,
        )

        m1, m2, m3 = st.columns(3)
        with m1:
            https_share = case_ctx.get("https_share")
            kpi_card(
                "HTTPS Share",
                f"{https_share:.1f}%" if isinstance(https_share, (int, float)) else "N/A",
                supporting="Estimated from merged SEO rows",
                accent="primary",
            )
        with m2:
            kpi_card(
                "Avg Query Length",
                f"{float(case_ctx.get('avg_query_words', 0.0)):.1f}",
                supporting="Words per voice query",
                accent="tertiary",
            )
        with m3:
            kpi_card(
                "Total Mapped URLs",
                f"{int(case_ctx.get('total_mapped_urls', 0)):,}",
                supporting="Across query-page mappings",
                accent="primary",
            )

        snippet_rank_df = case_ctx.get("snippet_rank_df")
        if isinstance(snippet_rank_df, pd.DataFrame) and not snippet_rank_df.empty:
            fig = px.box(
                snippet_rank_df,
                x="Snippet Type",
                y="Rank Position",
                title="Rank Variability by Snippet Type",
                color_discrete_sequence=[ADS_TOKENS["primary_container"]],
            )
            apply_plotly_ads_theme(fig)
            st.plotly_chart(fig, use_container_width=True)

def seo_insights_page(trained_models, feature_columns, results, supporting_sources: Optional[dict] = None):
    case_ctx = _compute_case_study_context(supporting_sources)

    st.markdown(
        """
<div style="margin-bottom: 1.25rem;">
    <div class="ads-h1">Actions</div>
    <div class="ads-subtitle">Strategic Action Center • SEO Insights</div>
</div>
""",
        unsafe_allow_html=True,
    )
    
    # Key findings summary
    best_model_name = max(results.items(), key=lambda x: x[1]['accuracy'])[0]
    best_accuracy = results[best_model_name]['accuracy']

    st.markdown(
        f"""
<div class="ads-card" style="padding: 1.25rem 1.35rem; position: relative; overflow: hidden; margin-bottom: 1rem;">
    <div style="position:absolute; inset:0; background: radial-gradient(circle at 10% 20%, rgba(77,142,255,0.18), transparent 55%);"></div>
    <div style="position:relative; display:flex; justify-content: space-between; align-items:flex-end; gap: 1rem; flex-wrap: wrap;">
        <div>
            <div style="font-family: Manrope, Inter, sans-serif; font-weight: 900; font-size: 1.4rem;">Executive Summary</div>
            <div class="ads-muted" style="margin-top:0.25rem; font-size: 0.95rem; line-height: 1.6;">
                Best model: <span style="color: var(--ads-tertiary); font-weight: 900;">{best_model_name}</span> at <span style="color: var(--ads-tertiary); font-weight: 900;">{best_accuracy:.1%}</span> accuracy.
            </div>
        </div>
        <div style="text-align:right;">
            <div style="font-family: Space Grotesk, Inter, sans-serif; font-weight: 900; color: var(--ads-primary); font-size: 0.85rem; letter-spacing: 0.18em; text-transform: uppercase;">Actionable Outputs</div>
            <div class="ads-muted" style="margin-top:0.25rem; font-size: 0.85rem;">Priority actions · Technical recommendations · Feature playbooks</div>
        </div>
    </div>
</div>
""",

        unsafe_allow_html=True,
    )

    if case_ctx:
        near_me_share = case_ctx.get("near_me_share")
        https_share = case_ctx.get("https_share")
        avg_urls_per_query = case_ctx.get("avg_urls_per_query")
        near_me_text = f"{near_me_share:.1f}%" if isinstance(near_me_share, (int, float)) else "N/A"
        https_text = f"{https_share:.1f}%" if isinstance(https_share, (int, float)) else "N/A"
        mapping_text = f"{avg_urls_per_query:.1f}" if isinstance(avg_urls_per_query, (int, float)) else "N/A"
        st.markdown(
            f"""
<div class="ads-glass" style="padding: 0.95rem 1.2rem; margin-bottom: 0.75rem;">
    <div style="font-family: Manrope, Inter, sans-serif; font-weight: 800; font-size: 1.00rem;">Evidence Snapshot Behind Recommendations</div>
    <div class="ads-muted" style="margin-top:0.25rem; font-size: 0.85rem; line-height: 1.65;">
        Near-me intent share: <b>{near_me_text}</b> · HTTPS share estimate: <b>{https_text}</b> ·
        Avg URLs mapped per query group: <b>{mapping_text}</b>
    </div>
</div>
""",
            unsafe_allow_html=True,
        )
    
    col1, col2 = st.columns(2)

    priority_actions, tech_recommendations = _build_evidence_actions(case_ctx)

    # Keep baseline options as fallback when evidence-derived list is short.
    fallback_priority = [
        "Mobile-first UX and accessibility hardening",
        "Question-first content (how/what/where/near me)",
        "Local SEO signals and citations",
    ]
    fallback_tech = [
        "Schema markup for entity understanding",
        "Core Web Vitals monitoring and remediation",
        "Comprehensive content depth and topical coverage",
    ]
    for item in fallback_priority:
        if len(priority_actions) >= 6:
            break
        if item not in priority_actions:
            priority_actions.append(item)
    for item in fallback_tech:
        if len(tech_recommendations) >= 6:
            break
        if item not in tech_recommendations:
            tech_recommendations.append(item)

    with col1:
        items_html = "".join(f"<li>{item}</li>" for item in priority_actions)
        st.markdown(
            f"""
<div class="ads-card" style="padding: 1.10rem 1.25rem; background: rgba(32,31,31,0.55); border-left: 3px solid var(--ads-tertiary);">
  <div style="font-family: Manrope, Inter, sans-serif; font-weight: 900; font-size: 1.05rem;">Priority Actions</div>
  <div class="ads-muted" style="margin-top:0.25rem; font-size: 0.85rem;">What to do first for measurable gains.</div>
  <ul class="ads-list">{items_html}</ul>
</div>
""",
            unsafe_allow_html=True,
        )

    with col2:
        items_html = "".join(f"<li>{item}</li>" for item in tech_recommendations)
        st.markdown(
            f"""
<div class="ads-card" style="padding: 1.10rem 1.25rem; background: rgba(32,31,31,0.55); border-left: 3px solid var(--ads-primary);">
  <div style="font-family: Manrope, Inter, sans-serif; font-weight: 900; font-size: 1.05rem;">Technical Recommendations</div>
  <div class="ads-muted" style="margin-top:0.25rem; font-size: 0.85rem;">Implementation and monitoring guidance.</div>
  <ul class="ads-list">{items_html}</ul>
</div>
""",
            unsafe_allow_html=True,
        )
    
    if 'Random Forest' in trained_models:
        st.markdown(
            """
<div class="ads-glass" style="padding: 1.0rem 1.25rem; margin-top: 0.75rem; margin-bottom: 0.75rem;">
  <div style="font-family: Manrope, Inter, sans-serif; font-weight: 900; font-size: 1.05rem;">Data-Driven Feature Playbooks</div>
  <div class="ads-muted" style="margin-top:0.25rem; font-size: 0.85rem;">Top drivers from the Random Forest importance signal.</div>
</div>
""",
            unsafe_allow_html=True,
        )

        rf_model = trained_models['Random Forest']
        importances = rf_model.feature_importances_
        
        feature_importance_df = pd.DataFrame({
            'Feature': feature_columns,
            'Importance': importances
        }).sort_values('Importance', ascending=False)
        
        # Top 5 features with recommendations
        top_5_features = feature_importance_df.head(5)
        
        for i, (_, row) in enumerate(top_5_features.iterrows(), 1):
            feature = row['Feature']
            importance = row['Importance']
            
            # Get full feature name and generate recommendations
            full_name = get_feature_full_name(feature)
            recommendations = get_feature_recommendations(feature)
            
            with st.expander(f"#{i} {feature} - {full_name} ({importance:.1%} importance)"):
                st.markdown(f"**Full Name:** {full_name}")
                st.markdown("**Optimization Recommendations:**")
                for rec in recommendations:
                    st.write(f"• {rec}")
    
        st.markdown(
                """
<div class="ads-glass" style="padding: 1.0rem 1.25rem; margin-top: 0.75rem; margin-bottom: 0.75rem;">
    <div style="font-family: Manrope, Inter, sans-serif; font-weight: 900; font-size: 1.05rem;">Operational Tracking</div>
</div>
""",
                unsafe_allow_html=True,
        )
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""**Key Metrics**\n\n- Voice search rankings\n- Featured snippet appearances\n- Mobile speed scores\n- Local search visibility""")
    
    with col2:
        st.markdown("""**Tools**\n\n- Google Search Console\n- PageSpeed Insights\n- Google Business Profile\n- SEMrush / Ahrefs""")
    
    with col3:
        st.markdown("""**Cadence**\n\n- Weekly: rankings & traffic\n- Monthly: technical audit\n- Quarterly: strategy review\n- Annually: full refresh""")

def get_feature_full_name(feature):
    """Get full name and description for feature abbreviations"""
    feature_mapping = {
        'RP': 'Rank Position - Current search engine ranking',
        'AR': 'Alexa Rank - Website popularity ranking',
        'MS': 'Mobile Speed - Mobile page loading speed score',
        'DS': 'Desktop Speed - Desktop page loading speed score', 
        'DA': 'Domain Authority - Website domain strength score',
        'PA': 'Page Authority - Individual page strength score',
        'TLC': 'Title Length Count - Number of characters in page title',
        'CWC': 'Content Word Count - Total words in page content',
        'ST': 'Site Trust - Website trustworthiness score',
        'LD': 'Link Density - Ratio of links to content',
        'Backlinks': 'Backlinks - Number of external sites linking to page',
        'TT': 'Title Tag - HTML title tag optimization',
        'MD': 'Meta Description - Page meta description quality',
        'H1': 'H1 Tag - Main heading tag optimization',
        'H2': 'H2 Tags - Secondary heading tags',
        'AL': 'Alt Text - Image alt attribute optimization',
        'IL': 'Internal Links - Links to other pages on same site',
        'EL': 'External Links - Links to other websites',
        'SSL': 'SSL Certificate - Secure connection status',
        'MF': 'Mobile Friendly - Mobile optimization score'
    }
    
    return feature_mapping.get(feature, f'{feature} - SEO Factor')

def get_feature_recommendations(feature):
    """Generate specific recommendations based on feature names"""
    feature_upper = feature.upper()
    
    if 'RP' in feature_upper or 'RANK' in feature_upper:
        return [
            "Focus on improving overall search ranking through quality content",
            "Optimize for featured snippets and position zero",
            "Build topical authority in your niche"
        ]
    elif 'SPEED' in feature_upper or 'MS' in feature or 'DS' in feature:
        return [
            "Optimize images and reduce file sizes",
            "Implement lazy loading and caching",
            "Use CDN for faster content delivery"
        ]
    elif 'DA' in feature or 'PA' in feature or 'AUTHORITY' in feature_upper:
        return [
            "Build high-quality backlinks from authoritative sites",
            "Create valuable, linkable content assets",
            "Engage in strategic partnerships"
        ]
    elif 'CONTENT' in feature_upper or 'CWC' in feature:
        return [
            "Create comprehensive, in-depth content",
            "Use natural language and conversational tone",
            "Answer common voice queries in your content"
        ]
    elif 'MOBILE' in feature_upper:
        return [
            "Ensure responsive design across all devices",
            "Optimize touch interfaces and navigation",
            "Test mobile user experience regularly"
        ]
    else:
        return [
            "Monitor this factor's impact on rankings",
            "Test optimization strategies for this metric",
            "Include in regular SEO audits"
        ]

if __name__ == "__main__":
    main()