"""
Restaurant Growth Potential Modeling
SkyCity Auckland Restaurants & Bars — Structural Growth Intelligence & Strategic Observatory

100% Self-Contained Streamlit Application:
- Auto-discovers data/auckland_restaurants.csv (with built-in CSV uploader fallback).
- Zero local helper-module imports — ready for 1-click Streamlit Community Cloud deployment.
- Full ML pipeline in-memory:
    • Data Forensics & Structural Identity Verification
    • Yeo-Johnson Power Transformation + PCA (2D & 3D) + t-SNE Non-Linear Manifold
    • K-Means (k=4 optimal), Ward Hierarchical (+ Dendrogram), DBSCAN, & Gaussian Mixture Model (soft probabilities)
    • Cross-Algorithm ARI Consensus & GMM Borderline / Transition Detection
    • Live-Weighted Growth Potential Index (GPI 0–100) + Monte Carlo Weight Stability
    • Break-Even Commission & Margin Fragility Stress Tests
    • Interactive What-If Counterfactual Strategy Simulator
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.stats import spearmanr
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import PowerTransformer, StandardScaler

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Restaurant Growth Potential Modeling | SkyCity Auckland",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Brand Theme: Obsidian Nocturne · Champagne Gold · Waitematā Cyan
# ---------------------------------------------------------------------------
T = {
    "bg": "#0A0F18",
    "surface": "#121A28",
    "surface_alt": "#172235",
    "border": "#24334B",
    "text": "#EDF2F7",
    "muted": "#8FA1BA",
    "gold": "#E5B96F",
    "cyan": "#38BDF8",
    "emerald": "#34D399",
    "coral": "#FB7185",
    "violet": "#A78BFA",
    "amber": "#FBBF24",
}

ARCH_COLORS: Dict[str, str] = {
    "Direct-Channel Flagships": T["emerald"],
    "Scaled Aggregator Engines": T["cyan"],
    "Sub-Scale Boutiques": T["violet"],
    "High-Cost Margin Bleeders": T["coral"],
}

ACTION_COLORS: Dict[str, str] = {
    "Scale & Replicate": T["emerald"],
    "Rebalance Channels": T["cyan"],
    "Grow Demand & Focus": T["gold"],
    "Turnaround / Stabilize": T["coral"],
}

CHANNEL_COLORS: Dict[str, str] = {
    "In-Store": T["emerald"],
    "Self-Delivery": T["gold"],
    "Uber Eats": T["coral"],
    "DoorDash": T["violet"],
}

SUBREGION_COORDS: Dict[str, Tuple[float, float]] = {
    "CBD": (-36.8485, 174.7633),
    "North Shore": (-36.7860, 174.7560),
    "West Auckland": (-36.8850, 174.6350),
    "South Auckland": (-36.9930, 174.8790),
}

PRESETS: Dict[str, Tuple[float, float, float, float]] = {
    "Balanced Portfolio": (0.25, 0.30, 0.25, 0.20),
    "Margin-First (Defensive)": (0.15, 0.45, 0.25, 0.15),
    "Direct-Channel Pivot": (0.20, 0.25, 0.40, 0.15),
    "Hyper-Growth & Scale": (0.40, 0.20, 0.20, 0.20),
}

PLOTLY_BASE = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor=T["surface"],
    font=dict(family="DM Sans, Segoe UI, sans-serif", color=T["text"], size=12),
    margin=dict(l=42, r=24, t=52, b=42),
    hoverlabel=dict(bgcolor="#0D1420", bordercolor=T["gold"], font=dict(color=T["text"], size=12)),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)"),
)


def inject_css() -> None:
    st.markdown(
        f"""
        <style>
          @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap');

          html, body, [class*="css"] {{
            font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            color: {T['text']};
          }}
          .stApp {{
            background:
              radial-gradient(1200px 600px at 8% -5%, rgba(229,185,111,0.08), transparent 60%),
              radial-gradient(1000px 600px at 95% 0%, rgba(56,189,248,0.08), transparent 55%),
              {T['bg']};
          }}
          h1, h2, h3, h4 {{
            font-family: 'Space Grotesk', sans-serif !important;
            letter-spacing: -0.02em;
            color: {T['text']} !important;
          }}
          section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #0D1420 0%, #090E17 100%);
            border-right: 1px solid {T['border']};
          }}
          section[data-testid="stSidebar"] h1,
          section[data-testid="stSidebar"] h2,
          section[data-testid="stSidebar"] h3,
          section[data-testid="stSidebar"] label,
          section[data-testid="stSidebar"] p,
          section[data-testid="stSidebar"] span {{
            color: {T['text']} !important;
          }}
          section[data-testid="stSidebar"] div[data-baseweb="select"] > div {{
            background-color: {T['surface_alt']} !important;
            border: 1px solid {T['border']} !important;
          }}
          section[data-testid="stSidebar"] .stMultiSelect span[data-baseweb="tag"] {{
            background-color: rgba(229,185,111,0.18) !important;
            border: 1px solid {T['gold']} !important;
            color: {T['gold']} !important;
          }}

          /* Hero Banner */
          .tgc-hero {{
            background: linear-gradient(125deg, #10192A 0%, #152238 55%, #1E293B 100%);
            border: 1px solid rgba(229,185,111,0.28);
            border-radius: 18px;
            padding: 26px 32px;
            margin-bottom: 18px;
            position: relative;
            overflow: hidden;
            box-shadow: 0 18px 48px rgba(0, 0, 0, 0.35);
          }}
          .tgc-hero::after {{
            content: "";
            position: absolute;
            right: -60px;
            top: -80px;
            width: 300px;
            height: 300px;
            background: radial-gradient(circle, rgba(229,185,111,0.22) 0%, transparent 70%);
            pointer-events: none;
          }}
          .tgc-kicker {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            letter-spacing: 0.16em;
            text-transform: uppercase;
            color: {T['gold']};
            margin-bottom: 6px;
          }}
          .tgc-title {{
            font-family: 'Space Grotesk', sans-serif;
            font-size: 32px;
            font-weight: 700;
            line-height: 1.12;
            margin: 0 0 8px 0;
            color: #FFFFFF;
          }}
          .tgc-sub {{
            color: {T['muted']};
            font-size: 14.5px;
            max-width: 820px;
            line-height: 1.5;
            margin: 0;
          }}
          .tgc-pill {{
            display: inline-block;
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            padding: 4px 10px;
            border-radius: 999px;
            background: rgba(56,189,248,0.12);
            border: 1px solid rgba(56,189,248,0.35);
            color: {T['cyan']};
            margin-right: 8px;
            margin-top: 12px;
          }}
          .tgc-pill-gold {{
            background: rgba(229,185,111,0.12);
            border-color: rgba(229,185,111,0.40);
            color: {T['gold']};
          }}

          /* KPI Cards */
          .kpi-grid {{
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 14px;
            margin-bottom: 18px;
          }}
          .kpi-card {{
            background: linear-gradient(160deg, {T['surface']} 0%, {T['surface_alt']} 100%);
            border: 1px solid {T['border']};
            border-top: 2px solid var(--accent, {T['gold']});
            border-radius: 14px;
            padding: 16px 18px;
            transition: transform 0.15s ease, border-color 0.15s ease;
          }}
          .kpi-card:hover {{
            transform: translateY(-2px);
            border-color: var(--accent, {T['gold']});
          }}
          .kpi-label {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 10.5px;
            text-transform: uppercase;
            letter-spacing: 0.09em;
            color: {T['muted']};
            margin-bottom: 6px;
          }}
          .kpi-value {{
            font-family: 'Space Grotesk', sans-serif;
            font-size: 25px;
            font-weight: 700;
            color: #FFFFFF;
            line-height: 1.1;
          }}
          .kpi-note {{
            font-size: 11.5px;
            color: {T['muted']};
            margin-top: 6px;
          }}

          /* Callout & Insight Cards */
          .insight-card {{
            background: {T['surface']};
            border: 1px solid {T['border']};
            border-left: 3px solid var(--accent, {T['cyan']});
            border-radius: 12px;
            padding: 14px 18px;
            margin-bottom: 12px;
          }}
          .insight-title {{
            font-family: 'Space Grotesk', sans-serif;
            font-size: 14px;
            font-weight: 600;
            color: #FFFFFF;
            margin-bottom: 4px;
          }}
          .insight-body {{
            font-size: 13px;
            color: {T['muted']};
            line-height: 1.48;
          }}

          /* Tabs styling */
          div[data-baseweb="tab-list"] {{
            gap: 8px;
            background: {T['surface']};
            padding: 6px;
            border-radius: 12px;
            border: 1px solid {T['border']};
            margin-bottom: 14px;
          }}
          button[data-baseweb="tab"] {{
            border-radius: 8px !important;
            padding: 8px 14px !important;
            font-family: 'Space Grotesk', sans-serif !important;
            font-size: 13px !important;
            font-weight: 600 !important;
            color: {T['muted']} !important;
            border: none !important;
          }}
          button[data-baseweb="tab"][aria-selected="true"] {{
            background: linear-gradient(120deg, rgba(229,185,111,0.20), rgba(56,189,248,0.16)) !important;
            color: {T['gold']} !important;
            border: 1px solid rgba(229,185,111,0.45) !important;
          }}
          div[data-baseweb="tab-highlight"] {{ display: none !important; }}

          /* Badges */
          .badge {{
            display: inline-block;
            padding: 3px 9px;
            border-radius: 999px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 10.5px;
            font-weight: 600;
            margin-right: 6px;
          }}
          .section-head {{
            font-family: 'Space Grotesk', sans-serif;
            font-size: 18px;
            font-weight: 700;
            color: #FFFFFF;
            margin: 10px 0 6px 0;
          }}
          .section-desc {{
            font-size: 13px;
            color: {T['muted']};
            margin-bottom: 12px;
          }}
          .metric-mini {{
            background: {T['surface_alt']};
            border: 1px solid {T['border']};
            border-radius: 10px;
            padding: 12px 14px;
            text-align: center;
          }}
          .metric-mini .lbl {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 10px;
            color: {T['muted']};
            text-transform: uppercase;
            letter-spacing: 0.08em;
          }}
          .metric-mini .val {{
            font-family: 'Space Grotesk', sans-serif;
            font-size: 21px;
            font-weight: 700;
            color: #FFFFFF;
            margin-top: 4px;
          }}
          @media (max-width: 1100px) {{
            .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
          }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_fig(fig: go.Figure, height: int = 410, title: str | None = None) -> go.Figure:
    fig.update_layout(**PLOTLY_BASE, height=height)
    if title:
        fig.update_layout(title=dict(text=title, font=dict(family="Space Grotesk, sans-serif", size=15, color="#FFFFFF"), x=0.01, xanchor="left"))
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.12)", linecolor=T["border"])
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.12)", linecolor=T["border"])
    return fig


def minmax(s: pd.Series) -> pd.Series:
    lo, hi = float(s.min()), float(s.max())
    return pd.Series(0.5, index=s.index) if np.isclose(hi, lo) else (s - lo) / (hi - lo)


# ---------------------------------------------------------------------------
# Data Discovery & Full ML Pipeline
# ---------------------------------------------------------------------------
def discover_csv() -> Path | None:
    candidates = [
        BASE_DIR / "data" / "auckland_restaurants.csv",
        BASE_DIR / "auckland_restaurants.csv",
        *BASE_DIR.rglob("auckland_restaurants.csv"),
    ]
    for p in candidates:
        if p.exists() and p.is_file():
            return p
    return None


def assign_archetype_names(df_tmp: pd.DataFrame, label_col: str) -> Dict[int, str]:
    """Deterministically map cluster IDs to meaningful strategic archetypes."""
    stats = df_tmp.groupby(label_col).agg(
        orders=("MonthlyOrders", "mean"),
        margin=("BlendedMargin", "mean"),
        sd=("SD_share", "mean"),
        agg=("AggShare", "mean"),
    )
    remaining = set(stats.index.tolist())
    mapping: Dict[int, str] = {}

    bleeder = stats.loc[list(remaining), "margin"].idxmin()
    mapping[int(bleeder)] = "High-Cost Margin Bleeders"
    remaining.remove(bleeder)

    flagship = stats.loc[list(remaining), "sd"].idxmax()
    mapping[int(flagship)] = "Direct-Channel Flagships"
    remaining.remove(flagship)

    boutique = stats.loc[list(remaining), "orders"].idxmin()
    mapping[int(boutique)] = "Sub-Scale Boutiques"
    remaining.remove(boutique)

    for r in remaining:
        mapping[int(r)] = "Scaled Aggregator Engines"
    return mapping


def assign_strategy(row: pd.Series) -> str:
    if row["TotalNetProfit"] < 0 or row["BlendedMargin"] < 0.02:
        return "Turnaround / Stabilize"
    if row["Archetype"] == "Direct-Channel Flagships":
        return "Scale & Replicate"
    if row["Archetype"] == "Scaled Aggregator Engines":
        return "Rebalance Channels"
    return "Grow Demand & Focus"


@st.cache_data(show_spinner="Running Restaurant Growth ML pipeline (PCA · t-SNE · K-Means · Ward · GMM · DBSCAN)…")
def run_pipeline(raw_bytes: bytes) -> Dict:
    from io import BytesIO

    df = pd.read_csv(BytesIO(raw_bytes)).copy()

    # Standardize column naming check
    required_cols = [
        "RestaurantID", "RestaurantName", "CuisineType", "Segment", "Subregion",
        "GrowthFactor", "AOV", "MonthlyOrders", "InStoreOrders", "UberEatsOrders",
        "DoorDashOrders", "SelfDeliveryOrders", "InStoreRevenue", "UberEatsRevenue",
        "DoorDashRevenue", "SelfDeliveryRevenue", "COGSRate", "OPEXRate",
        "CommissionRate", "DeliveryRadiusKM", "DeliveryCostPerOrder",
        "SD_DeliveryTotalCost", "InStoreNetProfit", "UberEatsNetProfit",
        "DoorDashNetProfit", "SelfDeliveryNetProfit", "InStoreShare",
        "UE_share", "DD_share", "SD_share",
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in CSV: {missing}")

    # Forensic checks (before enrichment)
    delivery_orders = df["UberEatsOrders"] + df["DoorDashOrders"] + df["SelfDeliveryOrders"]
    forensics = {
        "rows": len(df),
        "cols": df.shape[1],
        "nulls": int(df.isna().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
        "order_sum_max_err": float((delivery_orders + df["InStoreOrders"] - df["MonthlyOrders"]).abs().max()),
        "instore_share_vs_ratio_err": float((df["InStoreShare"] - df["InStoreOrders"] / delivery_orders).abs().max()),
        "delivery_share_sum": float(np.max(np.abs((df["UE_share"] + df["DD_share"] + df["SD_share"]) - 1.0))),
        "radius_cost_corr": float(df["DeliveryRadiusKM"].corr(df["DeliveryCostPerOrder"])),
        "cost_per_km_mean": float((df["DeliveryCostPerOrder"] / df["DeliveryRadiusKM"]).mean()),
        "aov_max_err": float(((df["InStoreRevenue"] + df["UberEatsRevenue"] + df["DoorDashRevenue"] + df["SelfDeliveryRevenue"]) / df["MonthlyOrders"] - df["AOV"]).abs().max()),
        "subregion_gf_deterministic": bool((df.groupby("Subregion")["GrowthFactor"].nunique() == 1).all()),
        "cuisine_mix_deterministic": bool((df.groupby("CuisineType")[["UE_share", "DD_share", "SD_share"]].nunique() == 1).all().all()),
    }

    # Feature Engineering & Core KPIs
    df["DeliveryOrders"] = delivery_orders
    df["AggregatorOrders"] = df["UberEatsOrders"] + df["DoorDashOrders"]
    df["TotalRevenue"] = (
        df["InStoreRevenue"] + df["UberEatsRevenue"] + df["DoorDashRevenue"] + df["SelfDeliveryRevenue"]
    )
    df["AggregatorRevenue"] = df["UberEatsRevenue"] + df["DoorDashRevenue"]
    df["TotalNetProfit"] = (
        df["InStoreNetProfit"] + df["UberEatsNetProfit"] + df["DoorDashNetProfit"] + df["SelfDeliveryNetProfit"]
    )
    df["AggregatorNetProfit"] = df["UberEatsNetProfit"] + df["DoorDashNetProfit"]
    df["PrimeCostRate"] = df["COGSRate"] + df["OPEXRate"]
    df["BlendedMargin"] = df["TotalNetProfit"] / df["TotalRevenue"]
    df["InStoreMargin"] = df["InStoreNetProfit"] / df["InStoreRevenue"]
    df["SelfDeliveryMargin"] = df["SelfDeliveryNetProfit"] / df["SelfDeliveryRevenue"]
    df["AggregatorMargin"] = df["AggregatorNetProfit"] / df["AggregatorRevenue"]
    df["InStorePctTotal"] = df["InStoreOrders"] / df["MonthlyOrders"]
    df["AggShare"] = df["UE_share"] + df["DD_share"]
    df["OrdersPerKM"] = df["DeliveryOrders"] / df["DeliveryRadiusKM"]
    df["SDCostRatio"] = df["SD_DeliveryTotalCost"] / df["SelfDeliveryRevenue"]

    # Unique Unit-Economics & Break-Even Metrics
    df["AggToSDUnitSaving"] = (df["CommissionRate"] * df["AOV"]) - df["DeliveryCostPerOrder"]
    df["MaxMigrationUplift"] = df["AggregatorOrders"] * df["AggToSDUnitSaving"]
    df["Migration25Uplift"] = 0.25 * df["MaxMigrationUplift"]
    df["BreakEvenCommission"] = (1.0 - df["PrimeCostRate"]).clip(lower=0.0)
    df["BreakEvenPrimeCostBuffer"] = df["BlendedMargin"]
    df["CommissionHeadroom"] = df["BreakEvenCommission"] - df["CommissionRate"]

    # KPI Pillars per Brief
    df["KPI_Scale"] = df["MonthlyOrders"] * df["GrowthFactor"]
    ch_margins = pd.DataFrame({
        "IS": df["InStoreMargin"],
        "UE": df["UberEatsNetProfit"] / df["UberEatsRevenue"],
        "DD": df["DoorDashNetProfit"] / df["DoorDashRevenue"],
        "SD": df["SelfDeliveryMargin"],
    })
    df["KPI_MarginStd"] = ch_margins.std(axis=1)
    df["KPI_CostDiscipline"] = 1.0 - minmax(df["PrimeCostRate"])
    df["KPI_ExpansionHeadroom"] = minmax(df["OrdersPerKM"]) * 0.55 + (1.0 - minmax(df["DeliveryRadiusKM"])) * 0.45
    df["KPI_RevenueQuality"] = df["AOV"] * (0.55 + 0.45 * (1.0 - minmax(df["KPI_MarginStd"])))

    # 4 Raw GPI Sub-Pillars (0-100 each)
    df["P_Growth"] = (0.45 * minmax(df["KPI_Scale"]) + 0.30 * minmax(df["GrowthFactor"]) + 0.25 * minmax(df["AOV"])) * 100.0
    df["P_Cost"] = (0.45 * (1.0 - minmax(df["PrimeCostRate"])) + 0.35 * minmax(df["BlendedMargin"]) + 0.20 * (1.0 - minmax(df["KPI_MarginStd"]))) * 100.0
    df["P_Channel"] = (0.45 * minmax(df["SD_share"]) + 0.35 * minmax(df["InStorePctTotal"]) + 0.20 * (1.0 - minmax(df["AggShare"]))) * 100.0
    df["P_Logistics"] = (0.50 * minmax(df["OrdersPerKM"]) + 0.30 * (1.0 - minmax(df["SDCostRatio"])) + 0.20 * minmax(df["AggToSDUnitSaving"])) * 100.0

    # Fragility badge
    def fragility_label(row: pd.Series) -> str:
        if row["TotalNetProfit"] < 0:
            return "Loss-Making"
        if row["BlendedMargin"] < 0.05:
            return "Critical (<5%)"
        if row["BlendedMargin"] < 0.12:
            return "Sensitive (5–12%)"
        return "Resilient (≥12%)"

    df["Fragility"] = df.apply(fragility_label, axis=1)

    # Geospatial coordinates (deterministic harbour-aware jitter around Auckland subregions)
    rng = np.random.default_rng(42)
    lats, lons = [], []
    spreads = {
        "CBD": (0.018, 0.022),
        "North Shore": (0.042, 0.048),
        "West Auckland": (0.042, 0.055),
        "South Auckland": (0.048, 0.058),
    }
    for sub in df["Subregion"]:
        base_lat, base_lon = SUBREGION_COORDS[sub]
        slat, slon = spreads[sub]
        lats.append(base_lat + rng.normal(0, slat * 0.45))
        lons.append(base_lon + rng.normal(0, slon * 0.45))
    df["Lat"] = lats
    df["Lon"] = lons

    # Preprocessing: Yeo-Johnson power transform (handles multi-scale & skew)
    num_feats = [
        "GrowthFactor", "AOV", "MonthlyOrders", "InStoreOrders", "UberEatsOrders",
        "DoorDashOrders", "SelfDeliveryOrders", "COGSRate", "OPEXRate", "CommissionRate",
        "DeliveryRadiusKM", "SD_DeliveryTotalCost", "InStoreNetProfit", "UberEatsNetProfit",
        "DoorDashNetProfit", "SelfDeliveryNetProfit", "InStorePctTotal", "UE_share",
        "DD_share", "SD_share", "OrdersPerKM", "BlendedMargin", "PrimeCostRate",
    ]
    pre_skew_max = float(df[num_feats].skew().abs().max())
    pt = PowerTransformer(method="yeo-johnson", standardize=True)
    X_scaled = pt.fit_transform(df[num_feats].values)
    post_skew_max = float(pd.DataFrame(X_scaled, columns=num_feats).skew().abs().max())

    # PCA (linear latent axes)
    pca = PCA(n_components=10, random_state=42)
    pcs = pca.fit_transform(X_scaled)
    evr = pca.explained_variance_ratio_
    cum_evr = np.cumsum(evr)
    n_pcs = 6  # explains ~86.7% variance
    X_c = pcs[:, :n_pcs]

    df["PC1"] = pcs[:, 0]
    df["PC2"] = pcs[:, 1]
    df["PC3"] = pcs[:, 2]
    loadings = pd.DataFrame(pca.components_[:4].T, index=num_feats, columns=["PC1", "PC2", "PC3", "PC4"])

    # t-SNE non-linear manifold (fast, reproducible, zero extra dependency)
    tsne = TSNE(n_components=2, perplexity=35, learning_rate="auto", init="pca", random_state=42, max_iter=600)
    emb = tsne.fit_transform(X_c)
    df["TSNE1"] = emb[:, 0]
    df["TSNE2"] = emb[:, 1]

    # Optimal K sweep (k = 3..8)
    k_rows = []
    for k in range(3, 9):
        km_t = KMeans(n_clusters=k, n_init=25, random_state=42).fit(X_c)
        gmm_t = GaussianMixture(n_components=k, n_init=6, random_state=42).fit(X_c)
        k_rows.append({
            "k": k,
            "Inertia": float(km_t.inertia_),
            "Silhouette": float(silhouette_score(X_c, km_t.labels_)),
            "Davies_Bouldin": float(davies_bouldin_score(X_c, km_t.labels_)),
            "Calinski_Harabasz": float(calinski_harabasz_score(X_c, km_t.labels_)),
            "GMM_BIC": float(gmm_t.bic(X_c)),
            "ARI_KM_GMM": float(adjusted_rand_score(km_t.labels_, gmm_t.predict(X_c))),
        })
    k_metrics = pd.DataFrame(k_rows)

    # Primary Tri-Model + GMM Ensemble at k = 4
    k_opt = 4
    km = KMeans(n_clusters=k_opt, n_init=40, random_state=42).fit(X_c)
    ward = AgglomerativeClustering(n_clusters=k_opt, linkage="ward").fit(X_c)
    gmm = GaussianMixture(n_components=k_opt, n_init=12, random_state=42).fit(X_c)
    gmm_labels = gmm.predict(X_c)
    gmm_probs = gmm.predict_proba(X_c)

    # DBSCAN robustness check (k-distance knee)
    nn = NearestNeighbors(n_neighbors=12).fit(X_c)
    dists, _ = nn.kneighbors(X_c)
    k_dists = np.sort(dists[:, -1])
    eps = float(np.percentile(k_dists, 90))
    db = DBSCAN(eps=eps, min_samples=12).fit(X_c)

    # ARI agreement matrix
    algo_labels = {
        "K-Means": km.labels_,
        "Ward": ward.labels_,
        "GMM": gmm_labels,
        "DBSCAN": db.labels_,
    }
    ari_mat = pd.DataFrame(index=algo_labels.keys(), columns=algo_labels.keys(), dtype=float)
    for a1, l1 in algo_labels.items():
        for a2, l2 in algo_labels.items():
            ari_mat.loc[a1, a2] = float(adjusted_rand_score(l1, l2))

    # Map archetype names
    df["Cluster_KM"] = km.labels_
    df["Cluster_Ward"] = ward.labels_
    df["Cluster_GMM"] = gmm_labels
    df["Cluster_DBSCAN"] = db.labels_
    arch_map = assign_archetype_names(df, "Cluster_KM")
    df["Archetype"] = df["Cluster_KM"].map(arch_map)

    # Align GMM components to K-Means archetypes via maximum overlap
    gmm_to_arch: Dict[int, str] = {}
    for g_id in range(k_opt):
        sub_mask = gmm_labels == g_id
        if sub_mask.any():
            gmm_to_arch[g_id] = df.loc[sub_mask, "Archetype"].value_counts().idxmax()
        else:
            gmm_to_arch[g_id] = "Unassigned"
    df["GMM_MaxProb"] = gmm_probs.max(axis=1)
    # Second highest probability for transition analysis
    sorted_idx = np.argsort(gmm_probs, axis=1)
    df["GMM_Primary"] = [gmm_to_arch[int(i)] for i in sorted_idx[:, -1]]
    df["GMM_RunnerUp"] = [gmm_to_arch[int(i)] for i in sorted_idx[:, -2]]
    df["GMM_Entropy"] = -np.sum(gmm_probs * np.log(np.clip(gmm_probs, 1e-12, 1.0)), axis=1)
    df["IsBorderline"] = df["GMM_MaxProb"] < 0.72
    df["IsDBSCANNoise"] = df["Cluster_DBSCAN"] == -1

    # Strategy label
    df["Strategy"] = df.apply(assign_strategy, axis=1)

    # Default GPI score (Balanced)
    w_def = PRESETS["Balanced Portfolio"]
    df["GPI"] = w_def[0] * df["P_Growth"] + w_def[1] * df["P_Cost"] + w_def[2] * df["P_Channel"] + w_def[3] * df["P_Logistics"]

    # Ward dendrogram on a stratified representative sample (120 branches) for crisp rendering
    sample_idx = df.groupby("Archetype", group_keys=False).apply(
        lambda g: g.sample(min(30, len(g)), random_state=42), include_groups=False
    ).index.to_numpy()
    Z = linkage(X_c[sample_idx], method="ward")

    # Stress-test curve (Prime Cost shocks 0..10pp and Commission shocks 0..10pp)
    shock_rows = []
    for pp in np.linspace(0, 10, 21):
        d_rate = pp / 100.0
        p_pc = df["TotalNetProfit"] - d_rate * df["TotalRevenue"]
        p_cm = df["TotalNetProfit"] - d_rate * df["AggregatorRevenue"]
        shock_rows.append({
            "Shock_pp": pp,
            "PC_Unprofitable_Pct": float((p_pc < 0).mean() * 100),
            "PC_TotalProfit_M": float(p_pc.sum() / 1e6),
            "CM_Unprofitable_Pct": float((p_cm < 0).mean() * 100),
            "CM_TotalProfit_M": float(p_cm.sum() / 1e6),
        })
    stress_df = pd.DataFrame(shock_rows)

    # Monte Carlo weight stability (400 Dirichlet draws)
    mc_rng = np.random.default_rng(2026)
    base_gpi = df["GPI"].values
    top_q_mask = base_gpi >= np.percentile(base_gpi, 75)
    P_mat = df[["P_Growth", "P_Cost", "P_Channel", "P_Logistics"]].values
    weights_draws = mc_rng.dirichlet([5, 6, 5, 4], size=400)
    rhos, top_overlap = [], []
    for w in weights_draws:
        s = P_mat @ w
        rhos.append(float(spearmanr(base_gpi, s).statistic))
        q_s = s >= np.percentile(s, 75)
        top_overlap.append(float((top_q_mask & q_s).sum() / top_q_mask.sum() * 100))

    return {
        "df": df,
        "X_c": X_c,
        "num_feats": num_feats,
        "pre_skew": pre_skew_max,
        "post_skew": post_skew_max,
        "evr": evr,
        "cum_evr": cum_evr,
        "n_pcs": n_pcs,
        "loadings": loadings,
        "k_metrics": k_metrics,
        "ari_mat": ari_mat,
        "eps": eps,
        "k_dists": k_dists,
        "Z": Z,
        "forensics": forensics,
        "stress_df": stress_df,
        "mc_rhos": np.array(rhos),
        "mc_top_overlap": np.array(top_overlap),
        "arch_map": arch_map,
    }


def apply_gpi_weights(df: pd.DataFrame, weights: Tuple[float, float, float, float]) -> pd.DataFrame:
    out = df.copy()
    tot = sum(weights)
    w = [x / tot for x in weights] if tot > 0 else [0.25, 0.25, 0.25, 0.25]
    out["GPI"] = w[0] * out["P_Growth"] + w[1] * out["P_Cost"] + w[2] * out["P_Channel"] + w[3] * out["P_Logistics"]
    q85, q65, q45, q25 = np.percentile(out["GPI"], [85, 65, 45, 25])
    out["Tier"] = pd.cut(
        out["GPI"],
        bins=[-1, q25, q45, q65, q85, 101],
        labels=["D · At-Risk", "C · Watchlist", "B · Core", "A · Contender", "S · Flagship"],
    ).astype(str)
    return out


# ---------------------------------------------------------------------------
# Reusable Visual Builders
# ---------------------------------------------------------------------------
def build_sankey(fdf: pd.DataFrame) -> go.Figure:
    archs = list(ARCH_COLORS.keys())
    acts = list(ACTION_COLORS.keys())
    labels = archs + acts
    node_colors = [ARCH_COLORS[a] for a in archs] + [ACTION_COLORS[a] for a in acts]
    src, tgt, val, link_cols = [], [], [], []
    ct = pd.crosstab(fdf["Archetype"], fdf["Strategy"])
    for a in archs:
        if a not in ct.index:
            continue
        for ac in acts:
            if ac not in ct.columns:
                continue
            v = int(ct.loc[a, ac])
            if v > 0:
                src.append(labels.index(a))
                tgt.append(labels.index(ac))
                val.append(v)
                hex_c = ARCH_COLORS[a].lstrip("#")
                r, g, b = int(hex_c[0:2], 16), int(hex_c[2:4], 16), int(hex_c[4:6], 16)
                link_cols.append(f"rgba({r},{g},{b},0.38)")
    fig = go.Figure(go.Sankey(
        arrangement="snap",
        node=dict(pad=16, thickness=18, line=dict(color="#0A0F18", width=1), label=labels, color=node_colors),
        link=dict(source=src, target=tgt, value=val, color=link_cols),
    ))
    return style_fig(fig, height=360, title="Archetype → Strategic Action Capital Flow")


def build_dendrogram_fig(Z: np.ndarray) -> go.Figure:
    d = dendrogram(Z, no_plot=True, color_threshold=0.7 * float(np.max(Z[:, 2])))
    fig = go.Figure()
    palette_cycle = [T["emerald"], T["cyan"], T["violet"], T["coral"], T["gold"]]
    color_map: Dict[str, str] = {}
    for xs, ys, col in zip(d["icoord"], d["dcoord"], d["color_list"]):
        if col not in color_map:
            color_map[col] = palette_cycle[len(color_map) % len(palette_cycle)]
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines",
            line=dict(color=color_map[col], width=1.6),
            hoverinfo="skip", showlegend=False,
        ))
    fig.update_xaxes(showticklabels=False, title_text="Stratified Sample of 120 Branches (30 per Archetype)")
    fig.update_yaxes(title_text="Ward Linkage Distance")
    return style_fig(fig, height=360, title="Ward Hierarchical Clustering Dendrogram (Balanced Sample)")


def build_radar_fig(df_all: pd.DataFrame, targets: List[pd.Series]) -> go.Figure:
    axes = [
        ("Growth & Scale", "P_Growth"),
        ("Cost Resilience", "P_Cost"),
        ("Direct Channel", "P_Channel"),
        ("Logistics Yield", "P_Logistics"),
        ("AOV Quality", "KPI_RevenueQuality"),
        ("In-Store Anchor", "InStorePctTotal"),
    ]
    cats = [a[0] for a in axes] + [axes[0][0]]

    # Precompute portfolio min/max
    bounds = {col: (float(df_all[col].min()), float(df_all[col].max())) for _, col in axes}

    def norm_row(row: pd.Series) -> List[float]:
        vals = []
        for _, col in axes:
            if col.startswith("P_"):
                vals.append(float(row[col]))
            else:
                lo, hi = bounds[col]
                vals.append(50.0 if np.isclose(hi, lo) else float((row[col] - lo) / (hi - lo) * 100.0))
        return vals + [vals[0]]

    avg_row = df_all[[c for _, c in axes]].mean()
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=norm_row(avg_row), theta=cats, name="Portfolio Avg",
        line=dict(color=T["muted"], width=2, dash="dash"),
        fill="toself", fillcolor="rgba(143,161,186,0.10)",
    ))
    comp_colors = [T["gold"], T["cyan"], T["emerald"]]
    for idx, row in enumerate(targets):
        col = comp_colors[idx % len(comp_colors)]
        hex_c = col.lstrip("#")
        rgb = f"{int(hex_c[0:2],16)},{int(hex_c[2:4],16)},{int(hex_c[4:6],16)}"
        fig.add_trace(go.Scatterpolar(
            r=norm_row(row), theta=cats,
            name=f"{row['RestaurantName']} (#{int(row['RestaurantID'])})",
            line=dict(color=col, width=2.6),
            fill="toself", fillcolor=f"rgba({rgb},0.16)",
        ))
    fig.update_layout(
        **PLOTLY_BASE,
        height=400,
        title=dict(text="Normalized Feature Contribution Radar (0–100 Scale)", font=dict(family="Space Grotesk, sans-serif", size=15, color="#FFFFFF"), x=0.01),
        polar=dict(
            bgcolor=T["surface"],
            radialaxis=dict(visible=True, range=[0, 100], gridcolor="rgba(255,255,255,0.10)", tickfont=dict(color=T["muted"], size=10)),
            angularaxis=dict(gridcolor="rgba(255,255,255,0.10)", tickfont=dict(color=T["text"], size=11.5)),
        ),
    )
    return fig


def build_auckland_map(fdf: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    # Stylized Waitematā coastline / harbour reference polygon (approx coordinates)
    harbour_lat = [-36.842, -36.839, -36.835, -36.842, -36.849, -36.845, -36.827, -36.815, -36.824, -36.836, -36.842]
    harbour_lon = [174.66, 174.70, 174.74, 174.765, 174.79, 174.83, 174.83, 174.78, 174.73, 174.69, 174.66]
    fig.add_trace(go.Scatter(
        x=harbour_lon, y=harbour_lat, mode="lines", fill="toself",
        fillcolor="rgba(56,189,248,0.12)", line=dict(color="rgba(56,189,248,0.40)", width=1.2),
        name="Waitematā Harbour", hoverinfo="skip",
    ))

    for arch, color in ARCH_COLORS.items():
        sub = fdf[fdf["Archetype"] == arch]
        if sub.empty:
            continue
        sizes = np.clip(sub["MonthlyOrders"] / 95.0, 5.5, 19.0)
        fig.add_trace(go.Scatter(
            x=sub["Lon"], y=sub["Lat"], mode="markers", name=arch,
            marker=dict(size=sizes, color=color, opacity=0.78, line=dict(color="#0A0F18", width=0.5)),
            customdata=np.stack([
                sub["RestaurantName"], sub["RestaurantID"], sub["Subregion"],
                sub["Segment"], sub["CuisineType"], sub["GPI"].round(1),
                sub["TotalNetProfit"].round(0), (sub["BlendedMargin"] * 100).round(1),
            ], axis=-1),
            hovertemplate=(
                "<b>%{customdata[0]}</b> (#%{customdata[1]})<br>"
                "%{customdata[2]} · %{customdata[3]} · %{customdata[4]}<br>"
                "GPI: <b>%{customdata[5]}</b> · Profit: <b>NZD %{customdata[6]:,.0f}/mo</b> (%{customdata[7]}%)<extra></extra>"
            ),
        ))

    # Subregion anchor labels
    for name, (lat, lon) in SUBREGION_COORDS.items():
        sub = fdf[fdf["Subregion"] == name]
        avg_gpi = sub["GPI"].mean() if len(sub) else float("nan")
        gf = sub["GrowthFactor"].iloc[0] if len(sub) else float("nan")
        txt = f"{name}<br>n={len(sub)} · GF={gf:.2f} · GPI {avg_gpi:.1f}" if len(sub) else f"{name} (n=0)"
        fig.add_annotation(
            x=lon, y=lat + 0.032, text=txt, showarrow=False,
            font=dict(family="JetBrains Mono, monospace", size=10, color=T["gold"]),
            bgcolor="rgba(10,15,24,0.82)", bordercolor="rgba(229,185,111,0.45)", borderwidth=1, borderpad=4,
        )

    fig.update_xaxes(title_text="Longitude (°E)", range=[174.55, 174.98])
    fig.update_yaxes(title_text="Latitude (°S)", range=[-37.07, -36.71], scaleanchor="x", scaleratio=1.25)
    return style_fig(fig, height=450, title="Auckland Spatial Footprint (Bubble Size = Monthly Orders · Colour = Archetype)")


# ---------------------------------------------------------------------------
# Main App
# ---------------------------------------------------------------------------
def main() -> None:
    inject_css()

    # Load dataset (auto-discovery + uploader fallback)
    csv_path = discover_csv()
    raw_bytes: bytes | None = None
    data_source_label = ""
    if csv_path is not None:
        raw_bytes = csv_path.read_bytes()
        data_source_label = f"Loaded: {csv_path.name}"

    with st.sidebar:
        st.markdown(
            f"""
            <div style="padding: 4px 0 12px 0; border-bottom: 1px solid {T['border']}; margin-bottom: 14px;">
              <div style="font-family:'JetBrains Mono',monospace;font-size:10px;color:{T['gold']};letter-spacing:0.18em;">SKYCITY AUCKLAND</div>
              <div style="font-family:'Space Grotesk',sans-serif;font-size:20px;font-weight:700;color:#FFFFFF;margin-top:2px;">◈ Restaurant Growth</div>
              <div style="font-size:11.5px;color:{T['muted']};margin-top:2px;">Strategic Growth Observatory</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        uploaded = st.file_uploader("Override Dataset (CSV)", type=["csv"], help="Optional: upload another dataset matching the 30-field schema.")
        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            data_source_label = f"Uploaded: {uploaded.name}"

    if raw_bytes is None:
        st.error("Dataset `auckland_restaurants.csv` not found. Please upload it via the sidebar.")
        st.stop()

    try:
        pipe = run_pipeline(raw_bytes)
    except Exception as exc:
        st.error(f"Pipeline error: {exc}")
        st.stop()

    df_base = pipe["df"]

    # Sidebar filters + GPI weight preset
    with st.sidebar:
        st.markdown(f"<div style='font-family:JetBrains Mono,monospace;font-size:10.5px;color:{T['gold']};letter-spacing:0.1em;margin-top:6px;'>PORTFOLIO FILTERS</div>", unsafe_allow_html=True)
        sel_sub = st.multiselect("Subregion", sorted(df_base["Subregion"].unique()), default=sorted(df_base["Subregion"].unique()))
        sel_seg = st.multiselect("Segment", sorted(df_base["Segment"].unique()), default=sorted(df_base["Segment"].unique()))
        sel_cui = st.multiselect("Cuisine Type", sorted(df_base["CuisineType"].unique()), default=sorted(df_base["CuisineType"].unique()))
        sel_arch = st.multiselect("Archetype", list(ARCH_COLORS.keys()), default=list(ARCH_COLORS.keys()))
        profit_filter = st.radio("Profitability Lens", ["All Branches", "Profitable Only", "Loss-Making Only"], horizontal=False)

        st.markdown(f"<div style='border-top:1px solid {T['border']};margin:14px 0 10px 0;'></div>", unsafe_allow_html=True)
        st.markdown(f"<div style='font-family:JetBrains Mono,monospace;font-size:10.5px;color:{T['gold']};letter-spacing:0.1em;'>GPI SCORING WEIGHTS</div>", unsafe_allow_html=True)
        preset = st.selectbox("Strategy Preset", list(PRESETS.keys()) + ["Custom"])
        if preset != "Custom":
            wg, wc, wch, wl = PRESETS[preset]
        else:
            wg = st.slider("Growth & Scale", 0.0, 1.0, 0.25, 0.05)
            wc = st.slider("Cost Resilience", 0.0, 1.0, 0.30, 0.05)
            wch = st.slider("Direct Channel", 0.0, 1.0, 0.25, 0.05)
            wl = st.slider("Logistics Yield", 0.0, 1.0, 0.20, 0.05)
        st.caption(f"Weights: G {wg:.0%} · C {wc:.0%} · Ch {wch:.0%} · L {wl:.0%}")
        st.caption(data_source_label)

    # Apply weights & filters
    df_scored = apply_gpi_weights(df_base, (wg, wc, wch, wl))
    mask = (
        df_scored["Subregion"].isin(sel_sub)
        & df_scored["Segment"].isin(sel_seg)
        & df_scored["CuisineType"].isin(sel_cui)
        & df_scored["Archetype"].isin(sel_arch)
    )
    if profit_filter == "Profitable Only":
        mask &= df_scored["TotalNetProfit"] >= 0
    elif profit_filter == "Loss-Making Only":
        mask &= df_scored["TotalNetProfit"] < 0
    fdf = df_scored[mask].copy()

    # Hero Banner
    st.markdown(
        f"""
        <div class="tgc-hero">
          <div class="tgc-kicker">SkyCity Auckland Restaurants &amp; Bars · Unified Mentor Capstone</div>
          <div class="tgc-title">Restaurant Growth Potential Modeling</div>
          <p class="tgc-sub">
            High-dimensional strategic classification, soft-archetype transition discovery, break-even margin stress testing,
            and counterfactual channel economics across <strong>{len(df_base):,} Auckland venues</strong> and <strong>30 operational dimensions</strong>.
          </p>
          <span class="tgc-pill tgc-pill-gold">4 Archetypes · K-Means + Ward + GMM + DBSCAN</span>
          <span class="tgc-pill">Active View: {len(fdf):,} / {len(df_base):,} Venues</span>
          <span class="tgc-pill">Preset: {preset}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if fdf.empty:
        st.warning("No restaurants match your current filter selection. Widen a sidebar filter to resume.")
        st.stop()

    # Portfolio KPI strip
    tot_rev = fdf["TotalRevenue"].sum()
    tot_prof = fdf["TotalNetProfit"].sum()
    bl_margin = (tot_prof / tot_rev * 100) if tot_rev > 0 else 0.0
    unprof_n = int((fdf["TotalNetProfit"] < 0).sum())
    unprof_pct = unprof_n / len(fdf) * 100
    agg_rev_share = fdf["AggregatorRevenue"].sum() / tot_rev * 100 if tot_rev > 0 else 0
    agg_prof_share = fdf["AggregatorNetProfit"].sum() / tot_prof * 100 if abs(tot_prof) > 1e-6 else 0
    uplift_25 = fdf["Migration25Uplift"].sum() / 1e6

    st.markdown(
        f"""
        <div class="kpi-grid">
          <div class="kpi-card" style="--accent:{T['gold']};">
            <div class="kpi-label">Monthly Revenue</div>
            <div class="kpi-value">NZD {tot_rev/1e6:,.2f}M</div>
            <div class="kpi-note">{fdf['MonthlyOrders'].sum():,.0f} orders · AOV ${fdf['AOV'].mean():.2f}</div>
          </div>
          <div class="kpi-card" style="--accent:{T['emerald'] if tot_prof >= 0 else T['coral']};">
            <div class="kpi-label">Monthly Net Profit</div>
            <div class="kpi-value">NZD {tot_prof/1e6:,.2f}M</div>
            <div class="kpi-note">{bl_margin:.2f}% blended margin</div>
          </div>
          <div class="kpi-card" style="--accent:{T['coral']};">
            <div class="kpi-label">Loss-Making Venues</div>
            <div class="kpi-value">{unprof_n:,} <span style="font-size:15px;color:{T['muted']};">({unprof_pct:.1f}%)</span></div>
            <div class="kpi-note">Driven by high Prime Cost</div>
          </div>
          <div class="kpi-card" style="--accent:{T['cyan']};">
            <div class="kpi-label">Aggregator Paradox</div>
            <div class="kpi-value">{agg_rev_share:.1f}% <span style="font-size:13px;color:{T['muted']};">rev</span></div>
            <div class="kpi-note">Generates only <b>{agg_prof_share:.1f}%</b> of net profit</div>
          </div>
          <div class="kpi-card" style="--accent:{T['violet']};">
            <div class="kpi-label">25% Shift Uplift</div>
            <div class="kpi-value">+NZD {uplift_25:,.2f}M</div>
            <div class="kpi-note">Monthly gain (UE/DD → Self-Deliv.)</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tabs = st.tabs([
        "01 · Executive Pulse",
        "02 · Manifold & Cluster Lab",
        "03 · GPI Scorecard & Stress Test",
        "04 · Restaurant Deep-Dive",
        "05 · Strategy Simulator",
        "06 · Forensics & Methodology",
    ])

    # =======================================================================
    # TAB 1: EXECUTIVE PULSE
    # =======================================================================
    with tabs[0]:
        c1, c2 = st.columns([1.15, 1.0])
        with c1:
            ch_names = ["In-Store", "Self-Delivery", "Uber Eats", "DoorDash"]
            rev_cols = ["InStoreRevenue", "SelfDeliveryRevenue", "UberEatsRevenue", "DoorDashRevenue"]
            prof_cols = ["InStoreNetProfit", "SelfDeliveryNetProfit", "UberEatsNetProfit", "DoorDashNetProfit"]
            ch_rev = [fdf[c].sum() / 1e6 for c in rev_cols]
            ch_prof = [fdf[c].sum() / 1e6 for c in prof_cols]
            fig_ch = go.Figure()
            fig_ch.add_trace(go.Bar(name="Gross Revenue (NZD M)", x=ch_names, y=ch_rev, marker_color=T["cyan"], text=[f"${v:.2f}M" for v in ch_rev], textposition="outside"))
            fig_ch.add_trace(go.Bar(name="Net Profit (NZD M)", x=ch_names, y=ch_prof, marker_color=T["gold"], text=[f"${v:.2f}M" for v in ch_prof], textposition="outside"))
            fig_ch.update_layout(barmode="group")
            fig_ch.update_yaxes(title_text="NZD Millions / Month")
            st.plotly_chart(style_fig(fig_ch, height=370, title="The Channel Profit Paradox: Revenue vs Net Profit"), width="stretch")

        with c2:
            st.plotly_chart(build_sankey(fdf), width="stretch")

        c3, c4 = st.columns([1.05, 1.0])
        with c3:
            fig_seg = px.box(
                fdf, x="Segment", y="TotalNetProfit", color="Segment",
                color_discrete_sequence=[T["emerald"], T["coral"], T["gold"], T["cyan"]],
                points=False,
            )
            fig_seg.add_hline(y=0, line_dash="dash", line_color=T["coral"], annotation_text="Break-Even", annotation_font_color=T["coral"])
            fig_seg.update_layout(showlegend=False)
            fig_seg.update_yaxes(title_text="Monthly Net Profit (NZD)")
            st.plotly_chart(style_fig(fig_seg, height=360, title="Segment Profit Distribution — Structural Full-Service Squeeze"), width="stretch")

        with c4:
            arch_sum = fdf.groupby("Archetype").agg(
                Count=("RestaurantID", "count"),
                Avg_GPI=("GPI", "mean"),
                Avg_Margin=("BlendedMargin", lambda s: s.mean() * 100),
                Avg_Profit=("TotalNetProfit", "mean"),
                Avg_Orders=("MonthlyOrders", "mean"),
                Agg_Share=("AggShare", lambda s: s.mean() * 100),
            ).reindex(list(ARCH_COLORS.keys())).dropna()
            fig_b = go.Figure()
            for arch, r in arch_sum.iterrows():
                fig_b.add_trace(go.Scatter(
                    x=[r["Avg_Orders"]], y=[r["Avg_Margin"]],
                    mode="markers+text", text=[f"{arch}<br>({int(r['Count'])})"],
                    textposition="top center", textfont=dict(color=T["text"], size=11),
                    marker=dict(size=max(18, r["Count"] / 10), color=ARCH_COLORS[arch], opacity=0.88, line=dict(color="#FFFFFF", width=1.2)),
                    name=arch,
                    hovertemplate=f"<b>{arch}</b><br>Count: {int(r['Count'])}<br>Avg Orders: {r['Avg_Orders']:.0f}<br>Margin: {r['Avg_Margin']:.1f}%<br>Avg Profit: NZD {r['Avg_Profit']:,.0f}<br>GPI: {r['Avg_GPI']:.1f}<extra></extra>",
                ))
            fig_b.add_hline(y=0, line_dash="dot", line_color=T["coral"])
            fig_b.update_layout(showlegend=False)
            fig_b.update_xaxes(title_text="Avg Monthly Orders")
            fig_b.update_yaxes(title_text="Avg Blended Net Margin (%)")
            st.plotly_chart(style_fig(fig_b, height=360, title="Archetype Positioning: Scale vs Margin"), width="stretch")

        # Strategic insight strip
        n_fs_loss = int(((df_base["Segment"] == "Full-service") & (df_base["TotalNetProfit"] < 0)).sum())
        n_fs_tot = int((df_base["Segment"] == "Full-service").sum())
        st.markdown(
            f"""
            <div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin-top:6px;">
              <div class="insight-card" style="--accent:{T['coral']};">
                <div class="insight-title">100% of Portfolio Losses Are Full-Service</div>
                <div class="insight-body">All <b>408 unprofitable venues</b> belong to the Full-service segment ({n_fs_loss}/{n_fs_tot}, {n_fs_loss/n_fs_tot*100:.1f}% loss rate) due to an average <b>87.5% Prime Cost</b>. Zero Cafes, QSRs, or Ghost Kitchens lose money overall.</div>
              </div>
              <div class="insight-card" style="--accent:{T['cyan']};">
                <div class="insight-title">Self-Delivery Wins on Every Single Branch</div>
                <div class="insight-body">Across all <b>1,696/1,696 venues</b>, self-delivery beats third-party commission by <b>NZD 8.44/order on average</b> (range NZD 3.09–14.33). Shifting just 25% of aggregator orders yields <b>+NZD 2.61M/month</b> portfolio-wide.</div>
              </div>
              <div class="insight-card" style="--accent:{T['gold']};">
                <div class="insight-title">Hidden Structural Couplings Uncovered</div>
                <div class="insight-body"><b>Subregion maps 1:1 to GrowthFactor</b> (CBD 0.99, North Shore 1.03, West 1.04, South 1.05), and <b>Cuisine fixes delivery mix</b> (Pizza 45% SD vs Chicken/Japanese/Kebabs 15% SD).</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Top & Bottom 5 movers
        st.markdown("<div class='section-head'>Portfolio Extremes (Current Filter)</div>", unsafe_allow_html=True)
        tc1, tc2 = st.columns(2)
        show_cols = ["RestaurantID", "RestaurantName", "Segment", "Subregion", "Archetype", "GPI", "TotalNetProfit"]
        with tc1:
            st.caption("Top 5 Highest GPI Venues")
            top5 = fdf.nlargest(5, "GPI")[show_cols].copy()
            top5["GPI"] = top5["GPI"].round(1)
            top5["TotalNetProfit"] = top5["TotalNetProfit"].map(lambda x: f"NZD {x:,.0f}")
            st.dataframe(top5, hide_index=True, width="stretch")
        with tc2:
            st.caption("Bottom 5 Most Urgent Turnaround Targets")
            bot5 = fdf.nsmallest(5, "GPI")[show_cols].copy()
            bot5["GPI"] = bot5["GPI"].round(1)
            bot5["TotalNetProfit"] = bot5["TotalNetProfit"].map(lambda x: f"NZD {x:,.0f}")
            st.dataframe(bot5, hide_index=True, width="stretch")

    # =======================================================================
    # TAB 2: MANIFOLD & CLUSTER LAB
    # =======================================================================
    with tabs[1]:
        st.markdown("<div class='section-head'>Dual-Manifold Cluster Observatory</div>", unsafe_allow_html=True)
        st.markdown("<div class='section-desc'>Compare linear PCA (2D & interactive 3D cube) against non-linear t-SNE projection, validate optimal <i>k</i> = 4 across K-Means, Ward, GMM, and DBSCAN, and surface borderline transitioning restaurants.</div>", unsafe_allow_html=True)

        m1, m2, m3 = st.columns([1.2, 1.0, 1.0])
        with m1:
            view_mode = st.radio("Embedding Space", ["PCA 2D", "PCA 3D Cube", "t-SNE 2D Manifold"], horizontal=True)
        with m2:
            color_by = st.selectbox("Colour By", ["Archetype", "Strategy", "Segment", "Subregion", "GMM Uncertainty (Borderline)", "DBSCAN Outliers"])
        with m3:
            show_noise = st.toggle("Highlight Borderline (GMM < 0.72)", value=False)

        color_map_arg = None
        if color_by == "Archetype":
            color_map_arg = ARCH_COLORS
        elif color_by == "Strategy":
            color_map_arg = ACTION_COLORS

        plot_df = fdf.copy()
        plot_df["GMM Uncertainty (Borderline)"] = np.where(plot_df["IsBorderline"], "Borderline (<0.72)", "Core (≥0.72)")
        plot_df["DBSCAN Outliers"] = np.where(plot_df["IsDBSCANNoise"], "DBSCAN Noise", "Dense Core")
        if color_by == "GMM Uncertainty (Borderline)":
            color_map_arg = {"Borderline (<0.72)": T["gold"], "Core (≥0.72)": "#334155"}
        elif color_by == "DBSCAN Outliers":
            color_map_arg = {"DBSCAN Noise": T["coral"], "Dense Core": T["cyan"]}

        if view_mode == "PCA 3D Cube":
            fig_m = px.scatter_3d(
                plot_df, x="PC1", y="PC2", z="PC3", color=color_by,
                color_discrete_map=color_map_arg,
                hover_data=["RestaurantName", "Segment", "Subregion", "GPI", "TotalNetProfit"],
                opacity=0.82,
            )
            fig_m.update_traces(marker=dict(size=3.8))
            fig_m.update_layout(
                **PLOTLY_BASE, height=500,
                title=dict(text=f"3D PCA Latent Space ({pipe['cum_evr'][2]*100:.1f}% variance captured)", font=dict(family="Space Grotesk, sans-serif", size=15, color="#FFFFFF")),
                scene=dict(
                    bgcolor=T["surface"],
                    xaxis=dict(title=f"PC1 ({pipe['evr'][0]*100:.1f}%)", gridcolor="rgba(255,255,255,0.08)", backgroundcolor=T["surface"]),
                    yaxis=dict(title=f"PC2 ({pipe['evr'][1]*100:.1f}%)", gridcolor="rgba(255,255,255,0.08)", backgroundcolor=T["surface"]),
                    zaxis=dict(title=f"PC3 ({pipe['evr'][2]*100:.1f}%)", gridcolor="rgba(255,255,255,0.08)", backgroundcolor=T["surface"]),
                ),
            )
            st.plotly_chart(fig_m, width="stretch")
        else:
            xcol, ycol = ("PC1", "PC2") if view_mode == "PCA 2D" else ("TSNE1", "TSNE2")
            xlabel = f"PC1 · Cost Pressure & Scale ({pipe['evr'][0]*100:.1f}%)" if view_mode == "PCA 2D" else "t-SNE Dimension 1"
            ylabel = f"PC2 · Channel Leverage ({pipe['evr'][1]*100:.1f}%)" if view_mode == "PCA 2D" else "t-SNE Dimension 2"
            fig_m = px.scatter(
                plot_df, x=xcol, y=ycol, color=color_by,
                color_discrete_map=color_map_arg,
                hover_data=["RestaurantID", "RestaurantName", "Segment", "Subregion", "GPI", "GMM_MaxProb"],
                opacity=0.82,
            )
            fig_m.update_traces(marker=dict(size=6.5, line=dict(width=0.4, color="#0A0F18")))
            if show_noise:
                bsub = plot_df[plot_df["IsBorderline"]]
                fig_m.add_trace(go.Scatter(
                    x=bsub[xcol], y=bsub[ycol], mode="markers",
                    name="Borderline Ring",
                    marker=dict(size=10, color="rgba(0,0,0,0)", line=dict(color=T["gold"], width=1.6)),
                    hoverinfo="skip",
                ))
            fig_m.update_xaxes(title_text=xlabel)
            fig_m.update_yaxes(title_text=ylabel)
            title_txt = f"{view_mode} — {color_by}" + (f" ({pipe['cum_evr'][1]*100:.1f}% var)" if view_mode == "PCA 2D" else " (perplexity=35)")
            st.plotly_chart(style_fig(fig_m, height=480, title=title_txt), width="stretch")

        # Validation Row: k-sweep, ARI Matrix, Dendrogram
        vc1, vc2 = st.columns([1.1, 0.9])
        with vc1:
            km_df = pipe["k_metrics"]
            fig_k = go.Figure()
            fig_k.add_trace(go.Scatter(x=km_df["k"], y=km_df["Davies_Bouldin"], mode="lines+markers", name="Davies-Bouldin (↓ better)", line=dict(color=T["cyan"], width=2.5)))
            fig_k.add_trace(go.Scatter(x=km_df["k"], y=km_df["ARI_KM_GMM"], mode="lines+markers", name="ARI (K-Means vs GMM ↑)", line=dict(color=T["gold"], width=2.5), yaxis="y2"))
            fig_k.add_trace(go.Scatter(x=km_df["k"], y=km_df["Silhouette"], mode="lines+markers", name="Silhouette (↑)", line=dict(color=T["emerald"], width=2.2, dash="dot"), yaxis="y2"))
            fig_k.add_vline(x=4, line_dash="dash", line_color=T["coral"], annotation_text="Selected k = 4", annotation_font_color=T["coral"])
            fig_k.update_layout(
                **PLOTLY_BASE, height=340,
                title=dict(text="Cluster Selection Diagnostics (k = 3 to 8)", font=dict(family="Space Grotesk, sans-serif", size=15, color="#FFFFFF")),
                xaxis=dict(title="Number of Clusters (k)", dtick=1, gridcolor="rgba(255,255,255,0.06)"),
                yaxis=dict(title="Davies-Bouldin Index", gridcolor="rgba(255,255,255,0.06)"),
                yaxis2=dict(title="Silhouette / ARI", overlaying="y", side="right", showgrid=False, range=[0.1, 0.7]),
            )
            st.plotly_chart(fig_k, width="stretch")

        with vc2:
            ari = pipe["ari_mat"]
            fig_ari = go.Figure(go.Heatmap(
                z=ari.values, x=ari.columns.tolist(), y=ari.index.tolist(),
                colorscale=[[0, "#121A28"], [0.5, "#1E4B63"], [1.0, T["gold"]]],
                text=np.round(ari.values, 3), texttemplate="%{text}",
                textfont=dict(color="#FFFFFF", size=12), zmin=0, zmax=1,
            ))
            st.plotly_chart(style_fig(fig_ari, height=340, title="Cross-Algorithm Consensus (Adjusted Rand Index)"), width="stretch")

        st.plotly_chart(build_dendrogram_fig(pipe["Z"]), width="stretch")

        # GMM Borderline / Transitioning Restaurants
        b_df = fdf[fdf["IsBorderline"]].sort_values("GMM_MaxProb").copy()
        st.markdown(f"<div class='section-head'>GMM Soft-Clustering: Borderline & Transitioning Venues ({len(b_df):,} detected)</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='section-desc'>Unlike hard K-Means, Gaussian Mixture probabilities reveal venues sitting between two archetypes (max membership &lt; 0.72) — ideal candidates for targeted strategic nudges. DBSCAN flags <b>{int(fdf['IsDBSCANNoise'].sum())}</b> geometric outliers (ε = {pipe['eps']:.2f}).</div>", unsafe_allow_html=True)
        if not b_df.empty:
            b_show = b_df[["RestaurantID", "RestaurantName", "Segment", "Subregion", "GMM_Primary", "GMM_RunnerUp", "GMM_MaxProb", "GPI", "TotalNetProfit"]].head(15).copy()
            b_show["GMM_MaxProb"] = (b_show["GMM_MaxProb"] * 100).round(1).astype(str) + "%"
            b_show["GPI"] = b_show["GPI"].round(1)
            b_show["TotalNetProfit"] = b_show["TotalNetProfit"].map(lambda x: f"NZD {x:,.0f}")
            b_show.columns = ["ID", "Restaurant", "Segment", "Subregion", "Primary Archetype", "Runner-Up", "Confidence", "GPI", "Net Profit/mo"]
            st.dataframe(b_show, hide_index=True, width="stretch")

    # =======================================================================
    # TAB 3: GPI SCORECARD & STRESS TEST
    # =======================================================================
    with tabs[2]:
        gc1, gc2 = st.columns([1.25, 0.95])
        with gc1:
            st.plotly_chart(build_auckland_map(fdf), width="stretch")
        with gc2:
            stress = pipe["stress_df"]
            fig_st = go.Figure()
            fig_st.add_trace(go.Scatter(x=stress["Shock_pp"], y=stress["PC_Unprofitable_Pct"], mode="lines+markers", name="Prime Cost Shock (% loss)", line=dict(color=T["coral"], width=2.5)))
            fig_st.add_trace(go.Scatter(x=stress["Shock_pp"], y=stress["CM_Unprofitable_Pct"], mode="lines+markers", name="Commission Shock (% loss)", line=dict(color=T["gold"], width=2.5)))
            fig_st.update_xaxes(title_text="Adverse Cost Shock (+percentage points)")
            fig_st.update_yaxes(title_text="Portfolio Loss-Making Share (%)")
            st.plotly_chart(style_fig(fig_st, height=450, title="Margin Fragility Stress Test (0 → +10pp)"), width="stretch")

        sc1, sc2 = st.columns([1.0, 1.0])
        with sc1:
            fig_gpi = px.histogram(
                fdf, x="GPI", color="Archetype", nbins=32, barmode="overlay",
                color_discrete_map=ARCH_COLORS, opacity=0.72,
            )
            fig_gpi.update_xaxes(title_text="Growth Potential Index (0–100)")
            fig_gpi.update_yaxes(title_text="Venue Count")
            st.plotly_chart(style_fig(fig_gpi, height=340, title="GPI Score Distribution by Archetype"), width="stretch")

        with sc2:
            rhos = pipe["mc_rhos"]
            fig_mc = go.Figure()
            fig_mc.add_trace(go.Histogram(x=rhos, nbinsx=24, marker_color=T["emerald"], opacity=0.82, name="Spearman ρ"))
            fig_mc.add_vline(x=float(np.median(rhos)), line_dash="dash", line_color=T["gold"], annotation_text=f"Median ρ = {np.median(rhos):.3f}", annotation_font_color=T["gold"])
            fig_mc.update_xaxes(title_text="Rank Correlation (Spearman ρ vs Baseline GPI)")
            fig_mc.update_yaxes(title_text="Draws (out of 400)")
            st.plotly_chart(style_fig(fig_mc, height=340, title=f"Monte Carlo Weight Stability (Top-Quartile Overlap: {pipe['mc_top_overlap'].mean():.1f}%)"), width="stretch")

        st.markdown("<div class='section-head'>Interactive Growth Potential Scorecard</div>", unsafe_allow_html=True)
        q_col1, q_col2 = st.columns([2, 1])
        with q_col1:
            search_q = st.text_input("Search by Restaurant Name or ID", placeholder="e.g., Urban Burgers or 25731")
        with q_col2:
            tier_pick = st.multiselect("Filter Tier", sorted(fdf["Tier"].unique()), default=sorted(fdf["Tier"].unique()))

        sc_df = fdf[fdf["Tier"].isin(tier_pick)].copy()
        if search_q.strip():
            q = search_q.strip().lower()
            sc_df = sc_df[sc_df["RestaurantName"].str.lower().str.contains(q) | sc_df["RestaurantID"].astype(str).str.contains(q)]
        sc_df = sc_df.sort_values("GPI", ascending=False)

        display_cols = [
            "RestaurantID", "RestaurantName", "CuisineType", "Segment", "Subregion",
            "Archetype", "Tier", "GPI", "Strategy", "Fragility",
            "MonthlyOrders", "TotalNetProfit", "BlendedMargin", "AggShare", "Migration25Uplift",
        ]
        fmt = sc_df[display_cols].copy()
        fmt["GPI"] = fmt["GPI"].round(1)
        fmt["BlendedMargin"] = (fmt["BlendedMargin"] * 100).round(1)
        fmt["AggShare"] = (fmt["AggShare"] * 100).round(1)
        fmt["TotalNetProfit"] = fmt["TotalNetProfit"].round(0)
        fmt["Migration25Uplift"] = fmt["Migration25Uplift"].round(0)
        fmt.columns = ["ID", "Restaurant", "Cuisine", "Segment", "Subregion", "Archetype", "Tier", "GPI", "Strategy", "Fragility", "Orders", "Profit/mo", "Margin%", "Agg%", "25% Shift+"]
        st.dataframe(fmt, hide_index=True, width="stretch", height=360)

        st.download_button(
            "↓ Download Filtered Scorecard (CSV)",
            data=sc_df[display_cols].to_csv(index=False).encode("utf-8"),
            file_name="restaurant_growth_scorecard.csv",
            mime="text/csv",
        )

    # =======================================================================
    # TAB 4: RESTAURANT DEEP-DIVE & RADAR
    # =======================================================================
    with tabs[3]:
        st.markdown("<div class='section-head'>Venue Diagnostic & Head-to-Head Radar</div>", unsafe_allow_html=True)
        options = fdf.sort_values("GPI", ascending=False).apply(
            lambda r: f"#{int(r['RestaurantID'])} · {r['RestaurantName']} ({r['Subregion']} · {r['Segment']} · GPI {r['GPI']:.1f})", axis=1
        ).tolist()
        id_lookup = fdf.sort_values("GPI", ascending=False)["RestaurantID"].tolist()
        opt_map = dict(zip(options, id_lookup))

        sel_opts = st.multiselect("Select 1 to 3 venues to inspect / compare", options, default=options[:1], max_selections=3)
        if not sel_opts:
            st.info("Pick at least one restaurant above.")
        else:
            sel_ids = [opt_map[o] for o in sel_opts]
            rows = [fdf[fdf["RestaurantID"] == i].iloc[0] for i in sel_ids]
            primary = rows[0]

            # Compact header badge strip for primary venue
            a_col = ARCH_COLORS.get(primary["Archetype"], T["gold"])
            s_col = ACTION_COLORS.get(primary["Strategy"], T["cyan"])
            st.markdown(
                f"""
                <div class="insight-card" style="--accent:{a_col};">
                  <div class="insight-title" style="font-size:18px;">
                    {primary['RestaurantName']} <span style="color:{T['muted']};font-weight:400;">(#{int(primary['RestaurantID'])})</span>
                    &nbsp;<span class="badge" style="background:rgba(229,185,111,0.16);color:{T['gold']};border:1px solid {T['gold']};">{primary['Tier']}</span>
                    <span class="badge" style="background:{a_col}22;color:{a_col};border:1px solid {a_col};">{primary['Archetype']}</span>
                    <span class="badge" style="background:{s_col}22;color:{s_col};border:1px solid {s_col};">{primary['Strategy']}</span>
                  </div>
                  <div class="insight-body">
                    {primary['Subregion']} (GF {primary['GrowthFactor']:.2f}) · {primary['Segment']} · {primary['CuisineType']} ·
                    Radius {primary['DeliveryRadiusKM']:.0f} km (NZD {primary['DeliveryCostPerOrder']:.2f}/order) ·
                    GMM Archetype Confidence: <b>{primary['GMM_MaxProb']*100:.1f}%</b>
                    {" (Transitioning toward <b>" + primary['GMM_RunnerUp'] + "</b>)" if primary['IsBorderline'] else ""}
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            dc1, dc2 = st.columns([1.05, 1.0])
            with dc1:
                st.plotly_chart(build_radar_fig(df_scored, rows), width="stretch")
            with dc2:
                ch_lbls = ["In-Store", "Self-Delivery", "Uber Eats", "DoorDash"]
                p_vals = [primary["InStoreNetProfit"], primary["SelfDeliveryNetProfit"], primary["UberEatsNetProfit"], primary["DoorDashNetProfit"]]
                bar_cols = [T["emerald"] if v >= 0 else T["coral"] for v in p_vals]
                fig_pnl = go.Figure(go.Bar(
                    x=ch_lbls, y=p_vals, marker_color=bar_cols,
                    text=[f"NZD {v:,.0f}" for v in p_vals], textposition="outside",
                ))
                fig_pnl.add_hline(y=0, line_color=T["muted"], line_width=1)
                fig_pnl.update_yaxes(title_text="Monthly Net Profit (NZD)")
                st.plotly_chart(style_fig(fig_pnl, height=400, title=f"Channel P&L Breakdown — {primary['RestaurantName']}"), width="stretch")

            # Mini KPI gauges row
            mc1, mc2, mc3, mc4, mc5 = st.columns(5)
            with mc1:
                st.markdown(f"<div class='metric-mini'><div class='lbl'>GPI Score</div><div class='val' style='color:{T['gold']};'>{primary['GPI']:.1f}</div></div>", unsafe_allow_html=True)
            with mc2:
                st.markdown(f"<div class='metric-mini'><div class='lbl'>Prime Cost</div><div class='val' style='color:{T['coral'] if primary['PrimeCostRate']>0.72 else T['emerald']};'>{primary['PrimeCostRate']*100:.1f}%</div></div>", unsafe_allow_html=True)
            with mc3:
                st.markdown(f"<div class='metric-mini'><div class='lbl'>Break-Even Comm.</div><div class='val' style='color:{T['cyan']};'>{primary['BreakEvenCommission']*100:.1f}%</div></div>", unsafe_allow_html=True)
            with mc4:
                st.markdown(f"<div class='metric-mini'><div class='lbl'>Agg → SD Saving</div><div class='val' style='color:{T['emerald']};'>${primary['AggToSDUnitSaving']:.2f}</div></div>", unsafe_allow_html=True)
            with mc5:
                st.markdown(f"<div class='metric-mini'><div class='lbl'>25% Shift Uplift</div><div class='val' style='color:{T['violet']};'>+${primary['Migration25Uplift']:,.0f}</div></div>", unsafe_allow_html=True)

            # Nearest Latent-Space Peers
            idx_p = df_base.index[df_base["RestaurantID"] == primary["RestaurantID"]][0]
            pos_p = df_base.index.get_loc(idx_p)
            X_c = pipe["X_c"]
            dists = np.linalg.norm(X_c - X_c[pos_p], axis=1)
            peer_pos = np.argsort(dists)[1:6]
            peers = df_scored.iloc[peer_pos][["RestaurantID", "RestaurantName", "Segment", "Subregion", "Archetype", "GPI", "TotalNetProfit", "PrimeCostRate"]].copy()
            peers["Similarity"] = (1.0 / (1.0 + dists[peer_pos]) * 100).round(1).astype(str) + "%"
            peers["GPI"] = peers["GPI"].round(1)
            peers["TotalNetProfit"] = peers["TotalNetProfit"].map(lambda x: f"NZD {x:,.0f}")
            peers["PrimeCostRate"] = (peers["PrimeCostRate"] * 100).round(1).astype(str) + "%"
            st.markdown("<div class='section-head' style='margin-top:14px;'>Nearest Latent-Space Peers (Benchmark Twins)</div>", unsafe_allow_html=True)
            st.dataframe(peers, hide_index=True, width="stretch")

    # =======================================================================
    # TAB 5: WHAT-IF STRATEGY SIMULATOR
    # =======================================================================
    with tabs[4]:
        st.markdown("<div class='section-head'>Counterfactual What-If Strategy Simulator</div>", unsafe_allow_html=True)
        st.markdown("<div class='section-desc'>Model live strategic interventions on your currently filtered cohort (or any segment/subregion) and quantify the exact monthly &amp; annualized NZD profit impact using each venue's own commission rate and delivery cost per km.</div>", unsafe_allow_html=True)

        sc1, sc2 = st.columns([0.95, 1.35])
        with sc1:
            st.markdown(f"<div style='font-family:JetBrains Mono,monospace;font-size:11px;color:{T['gold']};letter-spacing:0.1em;margin-bottom:8px;'>INTERVENTION LEVERS (n = {len(fdf):,} venues)</div>", unsafe_allow_html=True)
            shift_pct = st.slider("Shift Aggregator Orders → Self-Delivery (%)", 0, 80, 25, 5)
            pc_cut_pp = st.slider("Prime Cost Efficiency Gain (COGS + OPEX, -pp)", 0.0, 12.0, 2.0, 0.5)
            aov_lift_pct = st.slider("Menu / Bundle AOV Lift (%)", 0.0, 15.0, 3.0, 0.5)
            rad_trim_km = st.slider("Trim Extreme Delivery Radius (km, min 3km)", 0, 8, 2, 1)

            # Calculate exact counterfactual impact
            base_profit = float(fdf["TotalNetProfit"].sum())
            base_loss_n = int((fdf["TotalNetProfit"] < 0).sum())

            # 1) AOV lift applies incremental contribution margin across all orders
            new_aov = fdf["AOV"] * (1.0 + aov_lift_pct / 100.0)
            aov_rev_delta = fdf["MonthlyOrders"] * (new_aov - fdf["AOV"])
            eff_prime_new = (fdf["PrimeCostRate"] - pc_cut_pp / 100.0).clip(lower=0.25)
            aov_profit_delta = float((aov_rev_delta * (1.0 - eff_prime_new - fdf["CommissionRate"] * (fdf["AggregatorOrders"] / fdf["MonthlyOrders"]))).sum())

            # 2) Prime cost efficiency gain on base revenue
            pc_profit_delta = float((fdf["TotalRevenue"] * (fdf["PrimeCostRate"] - eff_prime_new)).sum())

            # 3) Radius trim reduces cost per self-delivery order at empirical NZD 0.296/km
            new_rad = (fdf["DeliveryRadiusKM"] - rad_trim_km).clip(lower=3.0)
            new_cost_per_order = new_rad * pipe["forensics"]["cost_per_km_mean"]
            rad_profit_delta = float(((fdf["DeliveryCostPerOrder"] - new_cost_per_order) * fdf["SelfDeliveryOrders"]).sum())

            # 4) Channel migration UE+DD -> Self-Delivery using new cost/order & new AOV
            shifted_orders = fdf["AggregatorOrders"] * (shift_pct / 100.0)
            unit_gain = (fdf["CommissionRate"] * new_aov) - new_cost_per_order
            shift_profit_delta = float((shifted_orders * unit_gain).sum())

            # Per-venue new profit
            venue_delta = (
                aov_rev_delta * (1.0 - eff_prime_new - fdf["CommissionRate"] * (fdf["AggregatorOrders"] / fdf["MonthlyOrders"]))
                + fdf["TotalRevenue"] * (fdf["PrimeCostRate"] - eff_prime_new)
                + (fdf["DeliveryCostPerOrder"] - new_cost_per_order) * fdf["SelfDeliveryOrders"]
                + shifted_orders * unit_gain
            )
            new_venue_profit = fdf["TotalNetProfit"] + venue_delta
            new_profit = base_profit + shift_profit_delta + pc_profit_delta + aov_profit_delta + rad_profit_delta
            new_loss_n = int((new_venue_profit < 0).sum())
            annual_gain = (new_profit - base_profit) * 12.0

            st.markdown(
                f"""
                <div class="insight-card" style="--accent:{T['emerald']};margin-top:12px;">
                  <div class="insight-title">Projected Portfolio Impact</div>
                  <div class="insight-body">
                    Monthly Profit: <b>NZD {base_profit/1e6:,.2f}M → NZD {new_profit/1e6:,.2f}M</b><br>
                    Annualized Uplift: <b style="color:{T['emerald']};">+NZD {annual_gain/1e6:,.2f}M / yr</b><br>
                    Loss-Making Branches: <b>{base_loss_n} → {new_loss_n}</b> ({base_loss_n - new_loss_n:+d} rescued)
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with sc2:
            fig_wf = go.Figure(go.Waterfall(
                orientation="v",
                measure=["absolute", "relative", "relative", "relative", "relative", "total"],
                x=["Baseline Profit", "Channel Shift", "Prime Cost Cut", "AOV Lift", "Radius Trim", "Projected Profit"],
                y=[base_profit / 1e6, shift_profit_delta / 1e6, pc_profit_delta / 1e6, aov_profit_delta / 1e6, rad_profit_delta / 1e6, 0],
                text=[
                    f"${base_profit/1e6:.2f}M", f"+${shift_profit_delta/1e6:.2f}M",
                    f"+${pc_profit_delta/1e6:.2f}M", f"+${aov_profit_delta/1e6:.2f}M",
                    f"+${rad_profit_delta/1e6:.2f}M", f"${new_profit/1e6:.2f}M",
                ],
                textposition="outside",
                connector=dict(line=dict(color=T["border"], width=1.5)),
                increasing=dict(marker=dict(color=T["emerald"])),
                decreasing=dict(marker=dict(color=T["coral"])),
                totals=dict(marker=dict(color=T["gold"])),
            ))
            fig_wf.update_yaxes(title_text="Monthly Net Profit (NZD Millions)")
            st.plotly_chart(style_fig(fig_wf, height=440, title="Live Profit Bridge: Baseline → Simulated Target"), width="stretch")

        # Top 15 turnaround beneficiaries
        sim_tbl = fdf[["RestaurantID", "RestaurantName", "Segment", "Subregion", "Archetype", "TotalNetProfit"]].copy()
        sim_tbl["Simulated_Profit"] = new_venue_profit
        sim_tbl["Monthly_Uplift"] = venue_delta
        sim_tbl["Rescued"] = np.where((sim_tbl["TotalNetProfit"] < 0) & (sim_tbl["Simulated_Profit"] >= 0), "YES", "")
        sim_tbl = sim_tbl.nlargest(12, "Monthly_Uplift")
        for c in ["TotalNetProfit", "Simulated_Profit", "Monthly_Uplift"]:
            sim_tbl[c] = sim_tbl[c].map(lambda x: f"NZD {x:,.0f}")
        st.markdown("<div class='section-head'>Top 12 Highest-Uplift Venues Under Current Scenario</div>", unsafe_allow_html=True)
        st.dataframe(sim_tbl, hide_index=True, width="stretch")

    # =======================================================================
    # TAB 6: FORENSICS & METHODOLOGY
    # =======================================================================
    with tabs[5]:
        f = pipe["forensics"]
        st.markdown("<div class='section-head'>Data Forensics & Structural Identity Audit</div>", unsafe_allow_html=True)
        st.markdown("<div class='section-desc'>Automated integrity verification across all 1,696 rows and 30 raw dimensions reveals five exact structural couplings baked into the dataset — critical context before deploying models in policy or investment decisions.</div>", unsafe_allow_html=True)

        fc_rows = [
            {"Check": "Dataset Completeness", "Result": f"{f['rows']:,} rows × {f['cols']} cols · {f['nulls']} nulls · {f['duplicates']} dupes", "Status": "PASS"},
            {"Check": "Order Conservation", "Result": f"max |InStore + UE + DD + SD − MonthlyOrders| = {f['order_sum_max_err']:.6f}", "Status": "EXACT"},
            {"Check": "InStoreShare Definition", "Result": f"Equals InStore / DeliveryOrders (err {f['instore_share_vs_ratio_err']:.5f}), NOT % of total — corrected via InStorePctTotal", "Status": "CORRECTED"},
            {"Check": "Delivery Cost Linearity", "Result": f"r(Radius, Cost/Order) = {f['radius_cost_corr']:.6f} (~NZD {f['cost_per_km_mean']:.3f}/km)", "Status": "STRUCTURAL"},
            {"Check": "Subregion ↔ GrowthFactor", "Result": "1:1 deterministic mapping (CBD 0.99, North Shore 1.03, West 1.04, South 1.05)", "Status": "STRUCTURAL"},
            {"Check": "Cuisine ↔ Channel Mix", "Result": "Fixed UE/DD/SD shares per cuisine (Pizza 45% SD vs Chicken/Japanese/Kebabs 15% SD)", "Status": "STRUCTURAL"},
            {"Check": "Yeo-Johnson Skew Reduction", "Result": f"Max |skew| reduced from {pipe['pre_skew']:.2f} → {pipe['post_skew']:.2f} across {len(pipe['num_feats'])} features", "Status": "NORMALIZED"},
        ]
        st.dataframe(pd.DataFrame(fc_rows), hide_index=True, width="stretch")

        lc1, lc2 = st.columns([1.2, 0.9])
        with lc1:
            ld = pipe["loadings"]
            fig_ld = go.Figure(go.Heatmap(
                z=ld.values, x=ld.columns.tolist(), y=ld.index.tolist(),
                colorscale=[[0, T["coral"]], [0.5, "#172235"], [1, T["cyan"]]],
                zmid=0, text=np.round(ld.values, 2), texttemplate="%{text}",
                textfont=dict(size=9.5, color="#FFFFFF"),
            ))
            st.plotly_chart(style_fig(fig_ld, height=540, title="PCA Latent Factor Loadings (PC1–PC4)"), width="stretch")
        with lc2:
            evr = pipe["evr"] * 100
            cum = pipe["cum_evr"] * 100
            pcs_lbl = [f"PC{i+1}" for i in range(len(evr))]
            fig_sc = go.Figure()
            fig_sc.add_trace(go.Bar(x=pcs_lbl, y=evr, name="Individual Variance (%)", marker_color=T["cyan"]))
            fig_sc.add_trace(go.Scatter(x=pcs_lbl, y=cum, name="Cumulative (%)", mode="lines+markers", line=dict(color=T["gold"], width=2.5), yaxis="y2"))
            fig_sc.add_hline(y=85, yref="y2", line_dash="dot", line_color=T["emerald"], annotation_text="85% threshold", annotation_font_color=T["emerald"])
            fig_sc.update_layout(
                **PLOTLY_BASE, height=320,
                title=dict(text="PCA Scree & Cumulative Explained Variance", font=dict(family="Space Grotesk, sans-serif", size=15, color="#FFFFFF")),
                yaxis=dict(title="Individual (%)"),
                yaxis2=dict(title="Cumulative (%)", overlaying="y", side="right", range=[0, 105], showgrid=False),
            )
            st.plotly_chart(fig_sc, width="stretch")

            st.markdown(
                f"""
                <div class="insight-card" style="--accent:{T['gold']};">
                  <div class="insight-title">Interpreted Latent Factors</div>
                  <div class="insight-body">
                    <b>PC1 ({pipe['evr'][0]*100:.1f}%) — Cost Pressure &amp; Margin Resilience:</b> Prime Cost vs Blended/Aggregator Net Profit.<br>
                    <b>PC2 ({pipe['evr'][1]*100:.1f}%) — Volume &amp; Order Scale:</b> Total Orders, Revenue, and In-Store anchor.<br>
                    <b>PC3 ({pipe['evr'][2]*100:.1f}%) — Channel Leverage:</b> Self-Delivery share vs Aggregator dependence.<br>
                    <b>PC4 ({pipe['evr'][3]*100:.1f}%) — Spatial Logistics &amp; Reach:</b> Delivery Radius &amp; Orders/km density.
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Downloads for reports if present
        st.markdown("<div class='section-head'>Deliverables & Downloads</div>", unsafe_allow_html=True)
        dl1, dl2, dl3 = st.columns(3)
        with dl1:
            st.download_button(
                "↓ Full Enriched Dataset (CSV)",
                data=df_scored.to_csv(index=False).encode("utf-8"),
                file_name="restaurant_growth_portfolio.csv",
                mime="text/csv",
                width="stretch",
            )
        with dl2:
            rp = BASE_DIR / "Research_Paper_Restaurant_Growth.pdf"
            if rp.exists():
                st.download_button("↓ Research Paper (PDF)", data=rp.read_bytes(), file_name=rp.name, mime="application/pdf", width="stretch")
            else:
                st.info("Research Paper PDF not generated yet.")
        with dl3:
            es = BASE_DIR / "Executive_Summary_Restaurant_Growth.pdf"
            if es.exists():
                st.download_button("↓ Executive Summary (PDF)", data=es.read_bytes(), file_name=es.name, mime="application/pdf", width="stretch")
            else:
                st.info("Executive Summary PDF not generated yet.")

    # Footer
    st.markdown(
        f"<div style='text-align:center;color:{T['muted']};font-size:11.5px;margin-top:24px;padding-top:12px;border-top:1px solid {T['border']};'>"
        f"Restaurant Growth Potential Modeling · SkyCity Auckland Restaurants &amp; Bars · Unified Mentor Capstone · 100% Self-Contained Analytics"
        f"</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
