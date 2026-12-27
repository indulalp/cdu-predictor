import streamlit as st
import pandas as pd
import numpy as np
import os
import sqlite3
import hashlib
import requests
import json
import joblib
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from lightgbm import LGBMRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from github import Github, GithubException

# --- App Config ---
st.set_page_config(
    page_title="CDU Hybrid Digital Twin Platform",
    page_icon="🛢️",
    layout="wide",
    initial_sidebar_state="expanded"
)
os.makedirs("models", exist_ok=True)
os.makedirs("data", exist_ok=True)

# ==============================================================================
# PREMIUM HIGH-CONTRAST INDUSTRIAL UI THEME (ZERO TEXT-BLENDING GUARANTEE)
# ==============================================================================
def apply_premium_ui():
    st.markdown("""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

            html, body, [class*="css"] {
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            }

            /* Main Workspace Canvas */
            .stApp {
                background-color: #F4F6F9;
                color: #0F172A;
            }

            .main .block-container {
                padding-top: 1.5rem;
                padding-bottom: 2.5rem;
                max-width: 1400px;
            }

            /* Explicit Readable Headings & Body Text on Light Canvas */
            .main h1, .main h2, .main h3, .main h4, .main h5, .main h6 {
                color: #0F172A !important;
                font-weight: 700 !important;
                letter-spacing: -0.02em;
            }
            .main p, .main li, .main span, .main label {
                color: #1E293B;
            }
            .main [data-testid="stCaptionContainer"] p,
            .main [data-testid="stCaptionContainer"] {
                color: #475569 !important;
                font-size: 0.85rem;
            }

            /* Executive Deep Navy Sidebar */
            [data-testid="stSidebar"] {
                background: linear-gradient(180deg, #0F172A 0%, #1E293B 100%) !important;
                border-right: 1px solid #334155;
            }
            [data-testid="stSidebar"] h1,
            [data-testid="stSidebar"] h2,
            [data-testid="stSidebar"] h3,
            [data-testid="stSidebar"] p,
            [data-testid="stSidebar"] span,
            [data-testid="stSidebar"] label,
            [data-testid="stSidebar"] div[role="radiogroup"] label div {
                color: #F8FAFC !important;
            }
            [data-testid="stSidebar"] hr {
                border-color: #334155 !important;
            }
            /* Sidebar Expander Styling */
            [data-testid="stSidebar"] [data-testid="stExpander"] {
                background-color: #1E293B !important;
                border: 1px solid #334155 !important;
                border-radius: 10px !important;
            }
            [data-testid="stSidebar"] [data-testid="stExpander"] summary {
                color: #F8FAFC !important;
                font-weight: 600 !important;
            }
            [data-testid="stSidebar"] input {
                background-color: #0F172A !important;
                color: #F8FAFC !important;
                border: 1px solid #475569 !important;
                border-radius: 8px !important;
            }
            [data-testid="stSidebar"] input::placeholder {
                color: #94A3B8 !important;
            }
            [data-testid="stSidebar"] .stButton > button {
                background-color: #0284C7 !important;
                color: #FFFFFF !important;
                border: none !important;
                border-radius: 8px !important;
                font-weight: 600 !important;
                width: 100%;
            }
            [data-testid="stSidebar"] .stButton > button:hover {
                background-color: #0369A1 !important;
                color: #FFFFFF !important;
            }
            [data-testid="stSidebar"] [data-testid="stAlert"] {
                background-color: rgba(16, 185, 129, 0.16) !important;
                border: 1px solid #10B981 !important;
                border-radius: 8px !important;
            }
            [data-testid="stSidebar"] [data-testid="stAlert"] p,
            [data-testid="stSidebar"] [data-testid="stAlert"] strong {
                color: #ECFDF5 !important;
            }

            /* Sidebar Brand Card */
            .sidebar-brand {
                padding: 14px 16px;
                background: rgba(255, 255, 255, 0.06);
                border: 1px solid rgba(148, 163, 184, 0.25);
                border-radius: 12px;
                margin-bottom: 16px;
            }
            .sidebar-brand-title {
                color: #F8FAFC;
                font-size: 1.15rem;
                font-weight: 800;
                letter-spacing: -0.02em;
                margin: 0;
            }
            .sidebar-brand-sub {
                color: #38BDF8;
                font-size: 0.75rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.08em;
                margin-top: 3px;
            }

            /* Premium Hero Banner */
            .hero-banner {
                background: linear-gradient(135deg, #0F172A 0%, #1E3A5F 60%, #0369A1 100%);
                padding: 24px 28px;
                border-radius: 14px;
                margin-bottom: 20px;
                box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.15);
                border: 1px solid #1E3A5F;
            }
            .hero-badge {
                display: inline-block;
                background-color: rgba(56, 189, 248, 0.2);
                color: #E0F2FE;
                border: 1px solid rgba(125, 211, 252, 0.45);
                padding: 4px 10px;
                border-radius: 999px;
                font-size: 0.72rem;
                font-weight: 700;
                letter-spacing: 0.08em;
                text-transform: uppercase;
                margin-bottom: 8px;
            }
            .hero-title {
                color: #FFFFFF !important;
                font-size: 1.75rem;
                font-weight: 800;
                margin: 0 0 6px 0;
                letter-spacing: -0.02em;
            }
            .hero-subtitle {
                color: #E2E8F0 !important;
                font-size: 0.95rem;
                font-weight: 400;
                margin: 0;
            }

            /* Elevated Metric Cards */
            [data-testid="stMetric"] {
                background-color: #FFFFFF !important;
                border: 1px solid #E2E8F0 !important;
                border-left: 4px solid #0284C7 !important;
                padding: 14px 18px !important;
                border-radius: 12px !important;
                box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04) !important;
            }
            [data-testid="stMetricLabel"] p,
            [data-testid="stMetricLabel"] label {
                color: #475569 !important;
                font-size: 0.80rem !important;
                font-weight: 600 !important;
                text-transform: uppercase;
                letter-spacing: 0.04em;
            }
            [data-testid="stMetricValue"] {
                color: #0F172A !important;
                font-size: 1.38rem !important;
                font-weight: 800 !important;
            }

            /* Inputs, Number Inputs & Selectboxes (Guaranteed Dark Text on White) */
            .main input, .main textarea {
                background-color: #FFFFFF !important;
                color: #0F172A !important;
                border: 1px solid #CBD5E1 !important;
                border-radius: 8px !important;
                font-weight: 500 !important;
            }
            .main div[data-baseweb="select"] > div {
                background-color: #FFFFFF !important;
                color: #0F172A !important;
                border: 1px solid #CBD5E1 !important;
                border-radius: 8px !important;
                flex-wrap: wrap !important;
                overflow-x: auto !important;
                max-height: 140px !important;
                overflow-y: auto !important;
            }
            .main div[data-baseweb="select"] span {
                color: #0F172A !important;
            }
            /* Multiselect Pill Tags */
            div[data-baseweb="tag"] {
                background-color: #E0F2FE !important;
                border: 1px solid #7DD3FC !important;
                border-radius: 6px !important;
                margin: 2px !important;
            }
            div[data-baseweb="tag"] span {
                color: #0C4A6E !important;
                font-weight: 600 !important;
            }
            div[data-baseweb="tag"] svg {
                fill: #0369A1 !important;
            }

            /* Radio Groups (High Contrast Labels) */
            .main div[role="radiogroup"] label {
                background-color: #FFFFFF;
                border: 1px solid #E2E8F0;
                padding: 8px 14px;
                border-radius: 8px;
                margin-right: 8px;
            }
            .main div[role="radiogroup"] label div {
                color: #0F172A !important;
                font-weight: 500 !important;
            }

            /* Primary & Secondary Buttons */
            .main .stButton > button[kind="primary"],
            .main .stFormSubmitButton > button[kind="primary"] {
                background: linear-gradient(135deg, #0369A1 0%, #0284C7 100%) !important;
                color: #FFFFFF !important;
                border: none !important;
                border-radius: 9px !important;
                padding: 0.55rem 1.2rem !important;
                font-weight: 700 !important;
                box-shadow: 0 4px 10px rgba(2, 132, 199, 0.25) !important;
                transition: all 0.15s ease-in-out;
            }
            .main .stButton > button[kind="primary"]:hover,
            .main .stFormSubmitButton > button[kind="primary"]:hover {
                background: linear-gradient(135deg, #075985 0%, #0369A1 100%) !important;
                color: #FFFFFF !important;
                transform: translateY(-1px);
            }
            .main .stButton > button[kind="secondary"],
            .main .stDownloadButton > button {
                background-color: #FFFFFF !important;
                color: #0F172A !important;
                border: 1.5px solid #CBD5E1 !important;
                border-radius: 9px !important;
                font-weight: 600 !important;
            }
            .main .stButton > button[kind="secondary"]:hover,
            .main .stDownloadButton > button:hover {
                background-color: #F1F5F9 !important;
                border-color: #0284C7 !important;
                color: #0369A1 !important;
            }

            /* Dataframes, Tables & Charts Card Wrappers */
            [data-testid="stDataFrame"],
            [data-testid="stTable"],
            [data-testid="stVegaLiteChart"] {
                background-color: #FFFFFF !important;
                border: 1px solid #E2E8F0 !important;
                border-radius: 12px !important;
                padding: 10px !important;
                box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04) !important;
            }
            [data-testid="stTable"] th {
                background-color: #F1F5F9 !important;
                color: #0F172A !important;
                font-weight: 700 !important;
            }
            [data-testid="stTable"] td {
                color: #1E293B !important;
                font-weight: 500 !important;
            }

            /* File Uploader */
            [data-testid="stFileUploader"] section {
                background-color: #FFFFFF !important;
                border: 1.5px dashed #94A3B8 !important;
                border-radius: 12px !important;
            }
            [data-testid="stFileUploader"] section * {
                color: #0F172A !important;
            }

            /* Expanders & Forms */
            .main [data-testid="stExpander"],
            .main [data-testid="stForm"] {
                background-color: #FFFFFF !important;
                border: 1px solid #E2E8F0 !important;
                border-radius: 12px !important;
                box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03) !important;
            }
            .main [data-testid="stExpander"] summary span {
                color: #0F172A !important;
                font-weight: 600 !important;
            }

            /* Alert / Status Banners (Strict High-Contrast Text) */
            .main div[data-testid="stAlert"] {
                border-radius: 10px !important;
                border-width: 1px !important;
            }
            .main div[data-testid="stAlert"] p,
            .main div[data-testid="stAlert"] strong,
            .main div[data-testid="stAlert"] code {
                color: #0F172A !important;
                font-weight: 500 !important;
            }

            /* Tabs */
            .main button[data-baseweb="tab"] {
                color: #475569 !important;
                font-weight: 600 !important;
                border-radius: 8px 8px 0 0;
            }
            .main button[data-baseweb="tab"][aria-selected="true"] {
                color: #0369A1 !important;
                border-bottom: 3px solid #0284C7 !important;
                font-weight: 700 !important;
            }

            /* Subtle Divider */
            .main hr {
                border-color: #CBD5E1 !important;
                margin: 1.5rem 0 !important;
            }
        </style>
    """, unsafe_allow_html=True)

def render_hero(badge, title, subtitle):
    st.markdown(f"""
        <div class="hero-banner">
            <div class="hero-badge">{badge}</div>
            <h1 class="hero-title">{title}</h1>
            <p class="hero-subtitle">{subtitle}</p>
        </div>
    """, unsafe_allow_html=True)

apply_premium_ui()

DB_PATH = "audit_telemetry.db"
GUEST_MODEL_FILE = "models/guest_model.pkl"
COT_MODEL_FILE = "models/cot_estimator.pkl"

# Physical Engineering Bounds for 6-cut CDU fractionation (Off-Gas, LPG, Naphtha, Kero, LAGO, Residue)
YIELD_BOUNDS = {
    'flow_offgas': (0.0005, 0.050),
    'flow_lpg': (0.0010, 0.040),
    'flow_naphtha': (0.050, 0.300),   # Accommodates full 250-430 t/h operational range
    'flow_kero': (0.020, 0.150),
    'flow_lago': (0.120, 0.350),      # Total atmospheric gas oil fraction
    'flow_residue': (0.350, 0.650)
}

# Thermodynamic zero-sum slopes: Lift exchanges between Residue and LAGO; lights remain flat
PHYSICS_SLOPES = {
    'flow_offgas': 0.00001,
    'flow_lpg': 0.00002,
    'flow_naphtha': 0.00005,
    'flow_kero': 0.00012,
    'flow_lago': 0.00158,     # Primary receiver of thermal lift
    'flow_residue': -0.00178  # Exact zero-sum balance: sum(slopes) == 0.0
}

DEFAULT_RCO_SLOPES = {
    'cot_degc': -0.140,
    'cot_avg_degc': -0.140,
    'stripping_steam_flow': -0.350,
    'flash_zone_p_kgcm2': 1.850,
    'crude_api': -0.120,
    'crude_flow': 0.0,
    'flow_rate': 0.0
}

# ==============================================================================
# EMBEDDED REAL REFINERY PLANT RUNS (MATCHING EXACT DCS SPREADSHEET HEADERS)
# ==============================================================================
EXCEL_RECORDS = [
    {"rco_rec_360": 6.3, "flow_rate": 1847.17, "crude_density": 852.87, "crude_api": 34.3938, "cot_degC": 350.12, "flash_zone_p_kgcm2": 1.43, "stripping_steam_flow": 13.2, "top_pa": 380.11, "kero_pa_flow_tph": 394.33, "lago_pa_flow_tph": 151.52, "top_temp_degC": 120.26, "lago_d86_95_degC": 243.27, "flow_offgas": 6.85, "flow_lpg": 17.8, "flow_naphtha": 332.64, "flow_kero": 78.36, "flow_lago": 442.39, "flow_residue": 978.09},
    {"rco_rec_360": 6.25, "flow_rate": 1918.67, "crude_density": 859.44, "crude_api": 33.1256, "cot_degC": 354.775, "flash_zone_p_kgcm2": 1.45, "stripping_steam_flow": 13.12, "top_pa": 397.46, "kero_pa_flow_tph": 348.58, "lago_pa_flow_tph": 135.02, "top_temp_degC": 117.21, "lago_d86_95_degC": 250.47, "flow_offgas": 3.67757, "flow_lpg": 21.6, "flow_naphtha": 332.98, "flow_kero": 106.2, "flow_lago": 434.0, "flow_residue": 1021.23},
    {"rco_rec_360": 14.5, "flow_rate": 1810.48, "crude_density": 849.89, "crude_api": 34.9755, "cot_degC": 354.825, "flash_zone_p_kgcm2": 1.5, "stripping_steam_flow": 13.5, "top_pa": 472.87, "kero_pa_flow_tph": 442.03, "lago_pa_flow_tph": 143.25, "top_temp_degC": 118.01, "lago_d86_95_degC": 248.21, "flow_offgas": 4.09316, "flow_lpg": 20.7, "flow_naphtha": 338.97, "flow_kero": 104.56, "flow_lago": 454.65, "flow_residue": 897.09},
    {"rco_rec_360": 6.3, "flow_rate": 1677.31, "crude_density": 863.02, "crude_api": 32.4427, "cot_degC": 356.17, "flash_zone_p_kgcm2": 1.42, "stripping_steam_flow": 13.84, "top_pa": 332.02, "kero_pa_flow_tph": 335.93, "lago_pa_flow_tph": 114.16, "top_temp_degC": 113.6, "lago_d86_95_degC": 243.76, "flow_offgas": 2.47341, "flow_lpg": 17.4, "flow_naphtha": 274.71, "flow_kero": 74.75, "flow_lago": 403.54, "flow_residue": 943.73},
    {"rco_rec_360": 2.0, "flow_rate": 1549.1, "crude_density": 867.91, "crude_api": 31.519, "cot_degC": 357.89, "flash_zone_p_kgcm2": 1.36, "stripping_steam_flow": 14.74, "top_pa": 270.81, "kero_pa_flow_tph": 251.45, "lago_pa_flow_tph": 109.57, "top_temp_degC": 109.78, "lago_d86_95_degC": 243.61, "flow_offgas": 2.40643, "flow_lpg": 16.3, "flow_naphtha": 248.36, "flow_kero": 82.75, "flow_lago": 355.85, "flow_residue": 870.43},
    {"rco_rec_360": 2.9, "flow_rate": 1366.14, "crude_density": 849.43, "crude_api": 35.0656, "cot_degC": 358.645, "flash_zone_p_kgcm2": 1.37, "stripping_steam_flow": 14.0, "top_pa": 271.14, "kero_pa_flow_tph": 238.39, "lago_pa_flow_tph": 98.24, "top_temp_degC": 114.7, "lago_d86_95_degC": 242.92, "flow_offgas": 2.0085, "flow_lpg": 14.2, "flow_naphtha": 236.45, "flow_kero": 83.46, "flow_lago": 351.23, "flow_residue": 709.18},
    {"rco_rec_360": 6.8, "flow_rate": 1827.41, "crude_density": 866.56, "crude_api": 31.773, "cot_degC": 351.285, "flash_zone_p_kgcm2": 1.48, "stripping_steam_flow": 13.9, "top_pa": 359.42, "kero_pa_flow_tph": 390.85, "lago_pa_flow_tph": 101.48, "top_temp_degC": 121.36, "lago_d86_95_degC": 244.17, "flow_offgas": 3.79992, "flow_lpg": 14.3, "flow_naphtha": 307.79, "flow_kero": 64.03, "flow_lago": 466.04, "flow_residue": 1021.18},
    {"rco_rec_360": 5.9, "flow_rate": 1609.22, "crude_density": 854.89, "crude_api": 34.0018, "cot_degC": 354.23, "flash_zone_p_kgcm2": 1.43, "stripping_steam_flow": 14.0, "top_pa": 316.88, "kero_pa_flow_tph": 343.26, "lago_pa_flow_tph": 93.0, "top_temp_degC": 121.95, "lago_d86_95_degC": 242.87, "flow_offgas": 2.1373, "flow_lpg": 14.1, "flow_naphtha": 290.58, "flow_kero": 57.21, "flow_lago": 419.08, "flow_residue": 891.33},
    {"rco_rec_360": 3.8, "flow_rate": 1491.72, "crude_density": 853.02, "crude_api": 34.3646, "cot_degC": 359.015, "flash_zone_p_kgcm2": 1.42, "stripping_steam_flow": 15.9, "top_pa": 353.21, "kero_pa_flow_tph": 334.69, "lago_pa_flow_tph": 97.0, "top_temp_degC": 117.91, "lago_d86_95_degC": 249.5, "flow_offgas": 5.76393, "flow_lpg": 10.9, "flow_naphtha": 324.65, "flow_kero": 75.83, "flow_lago": 386.87, "flow_residue": 766.75},
    {"rco_rec_360": 5.7, "flow_rate": 1253.22, "crude_density": 859.57, "crude_api": 33.1007, "cot_degC": 358.55, "flash_zone_p_kgcm2": 1.35, "stripping_steam_flow": 13.99, "top_pa": 270.4, "kero_pa_flow_tph": 256.87, "lago_pa_flow_tph": 95.18, "top_temp_degC": 115.92, "lago_d86_95_degC": 248.91, "flow_offgas": 0.68082, "flow_lpg": 15.2, "flow_naphtha": 195.74, "flow_kero": 68.45, "flow_lago": 354.82, "flow_residue": 631.37},
    {"rco_rec_360": 5.7, "flow_rate": 1926.91, "crude_density": 855.53, "crude_api": 33.878, "cot_degC": 347.955, "flash_zone_p_kgcm2": 1.56, "stripping_steam_flow": 17.5, "top_pa": 472.44, "kero_pa_flow_tph": 454.19, "lago_pa_flow_tph": 117.78, "top_temp_degC": 116.12, "lago_d86_95_degC": 246.93, "flow_offgas": 4.46463, "flow_lpg": 18.5, "flow_naphtha": 356.26, "flow_kero": 80.72, "flow_lago": 472.45, "flow_residue": 1009.91},
    {"rco_rec_360": 4.6, "flow_rate": 1954.94, "crude_density": 1005.86, "crude_api": 9.1616, "cot_degC": 350.21, "flash_zone_p_kgcm2": 1.49, "stripping_steam_flow": 17.98, "top_pa": 407.73, "kero_pa_flow_tph": 331.05, "lago_pa_flow_tph": 108.97, "top_temp_degC": 114.04, "lago_d86_95_degC": 250.31, "flow_offgas": 5.67824, "flow_lpg": 19.8, "flow_naphtha": 337.89, "flow_kero": 126.69, "flow_lago": 411.36, "flow_residue": 1059.74},
    {"rco_rec_360": 6.0, "flow_rate": 1955.56, "crude_density": 845.33, "crude_api": 35.8735, "cot_degC": 345.885, "flash_zone_p_kgcm2": 1.6, "stripping_steam_flow": 14.24, "top_pa": 501.5, "kero_pa_flow_tph": 434.37, "lago_pa_flow_tph": 94.98, "top_temp_degC": 117.89, "lago_d86_95_degC": 249.05, "flow_offgas": 6.71467, "flow_lpg": 16.3, "flow_naphtha": 371.91, "flow_kero": 128.9, "flow_lago": 455.7, "flow_residue": 1021.55},
    {"rco_rec_360": 9.7, "flow_rate": 1903.98, "crude_density": 837.54, "crude_api": 37.4303, "cot_degC": 339.7, "flash_zone_p_kgcm2": 1.72, "stripping_steam_flow": 11.98, "top_pa": 518.05, "kero_pa_flow_tph": 435.19, "lago_pa_flow_tph": 89.09, "top_temp_degC": 122.13, "lago_d86_95_degC": 246.84, "flow_offgas": 6.60169, "flow_lpg": 17.0, "flow_naphtha": 427.89, "flow_kero": 128.61, "flow_lago": 435.34, "flow_residue": 939.22},
    {"rco_rec_360": 5.3, "flow_rate": 1852.52, "crude_density": 863.13, "crude_api": 32.4218, "cot_degC": 349.37, "flash_zone_p_kgcm2": 1.5, "stripping_steam_flow": 17.0, "top_pa": 405.79, "kero_pa_flow_tph": 379.08, "lago_pa_flow_tph": 79.87, "top_temp_degC": 118.36, "lago_d86_95_degC": 253.46, "flow_offgas": 3.47714, "flow_lpg": 15.9, "flow_naphtha": 306.23, "flow_kero": 105.26, "flow_lago": 454.95, "flow_residue": 1020.43},
    {"rco_rec_360": 4.4, "flow_rate": 1903.44, "crude_density": 852.84, "crude_api": 34.3996, "cot_degC": 348.055, "flash_zone_p_kgcm2": 1.55, "stripping_steam_flow": 17.0, "top_pa": 500.05, "kero_pa_flow_tph": 466.85, "lago_pa_flow_tph": 96.67, "top_temp_degC": 121.27, "lago_d86_95_degC": 253.36, "flow_offgas": 4.85334, "flow_lpg": 15.0, "flow_naphtha": 340.5, "flow_kero": 111.76, "flow_lago": 474.09, "flow_residue": 996.26},
    {"rco_rec_360": 2.5, "flow_rate": 1918.92, "crude_density": 855.22, "crude_api": 33.938, "cot_degC": 350.02, "flash_zone_p_kgcm2": 1.59, "stripping_steam_flow": 17.7, "top_pa": 447.8, "kero_pa_flow_tph": 430.32, "lago_pa_flow_tph": 91.06, "top_temp_degC": 116.67, "lago_d86_95_degC": 249.48, "flow_offgas": 4.69515, "flow_lpg": 19.0, "flow_naphtha": 347.83, "flow_kero": 97.03, "flow_lago": 448.48, "flow_residue": 1045.83},
    {"rco_rec_360": 2.0, "flow_rate": 1907.06, "crude_density": 851.91, "crude_api": 34.5807, "cot_degC": 349.615, "flash_zone_p_kgcm2": 1.61, "stripping_steam_flow": 15.15, "top_pa": 483.63, "kero_pa_flow_tph": 443.99, "lago_pa_flow_tph": 86.15, "top_temp_degC": 119.53, "lago_d86_95_degC": 250.35, "flow_offgas": 4.11358, "flow_lpg": 16.9, "flow_naphtha": 352.8, "flow_kero": 112.57, "flow_lago": 451.35, "flow_residue": 1008.93},
    {"rco_rec_360": 5.8, "flow_rate": 1932.69, "crude_density": 846.23, "crude_api": 35.6955, "cot_degC": 350.255, "flash_zone_p_kgcm2": 1.68, "stripping_steam_flow": 17.89, "top_pa": 526.25, "kero_pa_flow_tph": 487.74, "lago_pa_flow_tph": 86.1, "top_temp_degC": 121.7, "lago_d86_95_degC": 253.09, "flow_offgas": 6.23427, "flow_lpg": 16.6, "flow_naphtha": 355.93, "flow_kero": 114.39, "flow_lago": 476.78, "flow_residue": 996.47},
    {"rco_rec_360": 5.8, "flow_rate": 1918.36, "crude_density": 855.12, "crude_api": 33.9573, "cot_degC": 348.815, "flash_zone_p_kgcm2": 1.56, "stripping_steam_flow": 16.78, "top_pa": 494.4, "kero_pa_flow_tph": 456.44, "lago_pa_flow_tph": 83.73, "top_temp_degC": 121.17, "lago_d86_95_degC": 251.37, "flow_offgas": 4.87445, "flow_lpg": 13.3, "flow_naphtha": 357.87, "flow_kero": 110.87, "flow_lago": 459.52, "flow_residue": 1011.99},
    {"rco_rec_360": 6.5, "flow_rate": 1936.5, "crude_density": 860.55, "crude_api": 32.9133, "cot_degC": 349.16, "flash_zone_p_kgcm2": 1.51, "stripping_steam_flow": 18.48, "top_pa": 431.57, "kero_pa_flow_tph": 401.09, "lago_pa_flow_tph": 75.03, "top_temp_degC": 117.64, "lago_d86_95_degC": 251.18, "flow_offgas": 3.58797, "flow_lpg": 11.3, "flow_naphtha": 316.25, "flow_kero": 113.15, "flow_lago": 456.9, "flow_residue": 1070.99},
    {"rco_rec_360": 7.5, "flow_rate": 1930.41, "crude_density": 852.04, "crude_api": 34.5554, "cot_degC": 347.295, "flash_zone_p_kgcm2": 1.61, "stripping_steam_flow": 15.58, "top_pa": 493.84, "kero_pa_flow_tph": 447.63, "lago_pa_flow_tph": 104.42, "top_temp_degC": 124.66, "lago_d86_95_degC": 250.38, "flow_offgas": 4.49535, "flow_lpg": 9.5, "flow_naphtha": 385.91, "flow_kero": 116.01, "flow_lago": 449.56, "flow_residue": 978.09},
    {"rco_rec_360": 17.5, "flow_rate": 1918.27, "crude_density": 851.29, "crude_api": 34.7017, "cot_degC": 345.85, "flash_zone_p_kgcm2": 1.61, "stripping_steam_flow": 16.82, "top_pa": 481.09, "kero_pa_flow_tph": 435.09, "lago_pa_flow_tph": 97.26, "top_temp_degC": 121.2, "lago_d86_95_degC": 248.86, "flow_offgas": 5.8292, "flow_lpg": 12.0, "flow_naphtha": 364.45, "flow_kero": 115.22, "flow_lago": 455.99, "flow_residue": 980.88},
    {"rco_rec_360": 9.0, "flow_rate": 1927.75, "crude_density": 850.14, "crude_api": 34.9265, "cot_degC": 347.875, "flash_zone_p_kgcm2": 1.64, "stripping_steam_flow": 16.39, "top_pa": 509.63, "kero_pa_flow_tph": 436.59, "lago_pa_flow_tph": 99.84, "top_temp_degC": 123.48, "lago_d86_95_degC": 251.83, "flow_offgas": 6.69661, "flow_lpg": 9.8, "flow_naphtha": 368.87, "flow_kero": 132.25, "flow_lago": 455.55, "flow_residue": 980.66},
    {"rco_rec_360": 9.5, "flow_rate": 1923.81, "crude_density": 848.7, "crude_api": 35.2089, "cot_degC": 347.885, "flash_zone_p_kgcm2": 1.67, "stripping_steam_flow": 15.4, "top_pa": 479.77, "kero_pa_flow_tph": 413.04, "lago_pa_flow_tph": 91.79, "top_temp_degC": 124.13, "lago_d86_95_degC": 251.27, "flow_offgas": 6.4344, "flow_lpg": 12.7, "flow_naphtha": 392.29, "flow_kero": 122.13, "flow_lago": 435.13, "flow_residue": 978.07},
    {"rco_rec_360": 8.6, "flow_rate": 1912.23, "crude_density": 847.34, "crude_api": 35.4765, "cot_degC": 344.005, "flash_zone_p_kgcm2": 1.7, "stripping_steam_flow": 16.22, "top_pa": 457.27, "kero_pa_flow_tph": 369.21, "lago_pa_flow_tph": 91.0, "top_temp_degC": 123.75, "lago_d86_95_degC": 252.06, "flow_offgas": 6.38299, "flow_lpg": 14.9, "flow_naphtha": 409.1, "flow_kero": 130.82, "flow_lago": 421.53, "flow_residue": 948.96},
    {"rco_rec_360": 7.5, "flow_rate": 1901.46, "crude_density": 854.64, "crude_api": 34.0502, "cot_degC": 342.505, "flash_zone_p_kgcm2": 1.64, "stripping_steam_flow": 16.46, "top_pa": 415.05, "kero_pa_flow_tph": 363.42, "lago_pa_flow_tph": 81.74, "top_temp_degC": 120.44, "lago_d86_95_degC": 247.37, "flow_offgas": 6.9908, "flow_lpg": 17.2, "flow_naphtha": 376.86, "flow_kero": 109.58, "flow_lago": 416.74, "flow_residue": 995.98},
    {"rco_rec_360": 5.5, "flow_rate": 1925.99, "crude_density": 865.98, "crude_api": 31.8824, "cot_degC": 348.125, "flash_zone_p_kgcm2": 1.54, "stripping_steam_flow": 18.62, "top_pa": 411.02, "kero_pa_flow_tph": 363.63, "lago_pa_flow_tph": 72.5, "top_temp_degC": 116.39, "lago_d86_95_degC": 247.66, "flow_offgas": 5.60006, "flow_lpg": 16.61, "flow_naphtha": 297.14, "flow_kero": 109.66, "flow_lago": 436.39, "flow_residue": 1060.59},
    {"rco_rec_360": 7.6, "flow_rate": 1928.21, "crude_density": 863.07, "crude_api": 32.4332, "cot_degC": 348.415, "flash_zone_p_kgcm2": 1.55, "stripping_steam_flow": 16.28, "top_pa": 421.71, "kero_pa_flow_tph": 353.83, "lago_pa_flow_tph": 79.72, "top_temp_degC": 118.67, "lago_d86_95_degC": 249.86, "flow_offgas": 6.63358, "flow_lpg": 16.63, "flow_naphtha": 318.9, "flow_kero": 120.58, "flow_lago": 431.31, "flow_residue": 1034.16},
    {"rco_rec_360": 6.5, "flow_rate": 1879.54, "crude_density": 851.99, "crude_api": 34.5652, "cot_degC": 349.295, "flash_zone_p_kgcm2": 1.72, "stripping_steam_flow": 16.22, "top_pa": 449.72, "kero_pa_flow_tph": 405.63, "lago_pa_flow_tph": 74.06, "top_temp_degC": 121.11, "lago_d86_95_degC": 249.05, "flow_offgas": 3.7188, "flow_lpg": 16.21, "flow_naphtha": 372.51, "flow_kero": 115.2, "flow_lago": 427.47, "flow_residue": 944.43},
    {"rco_rec_360": 6.1, "flow_rate": 1808.86, "crude_density": 861.02, "crude_api": 32.8235, "cot_degC": 346.985, "flash_zone_p_kgcm2": 1.54, "stripping_steam_flow": 16.51, "top_pa": 330.81, "kero_pa_flow_tph": 330.88, "lago_pa_flow_tph": 76.53, "top_temp_degC": 127.86, "lago_d86_95_degC": 245.92, "flow_offgas": 7.48411, "flow_lpg": 15.6, "flow_naphtha": 307.58, "flow_kero": 85.3, "flow_lago": 416.11, "flow_residue": 976.79},
    {"rco_rec_360": 5.2, "flow_rate": 1924.56, "crude_density": 870.21, "crude_api": 31.0882, "cot_degC": 350.1, "flash_zone_p_kgcm2": 1.6, "stripping_steam_flow": 17.6, "top_pa": 315.07, "kero_pa_flow_tph": 302.87, "lago_pa_flow_tph": 69.25, "top_temp_degC": 125.06, "lago_d86_95_degC": 250.35, "flow_offgas": 7.2505, "flow_lpg": 16.6, "flow_naphtha": 320.93, "flow_kero": 95.07, "flow_lago": 426.2, "flow_residue": 1058.51},
    {"rco_rec_360": 7.0, "flow_rate": 1906.04, "crude_density": 872.9, "crude_api": 30.5871, "cot_degC": 350.33, "flash_zone_p_kgcm2": 1.54, "stripping_steam_flow": 14.5, "top_pa": 321.45, "kero_pa_flow_tph": 350.39, "lago_pa_flow_tph": 86.29, "top_temp_degC": 126.0, "lago_d86_95_degC": 246.0, "flow_offgas": 9.05315, "flow_lpg": 16.44, "flow_naphtha": 307.34, "flow_kero": 74.34, "flow_lago": 439.31, "flow_residue": 1059.56},
    {"rco_rec_360": 7.4, "flow_rate": 1830.22, "crude_density": 867.15, "crude_api": 31.6619, "cot_degC": 349.495, "flash_zone_p_kgcm2": 1.63, "stripping_steam_flow": 14.0, "top_pa": 318.33, "kero_pa_flow_tph": 325.7, "lago_pa_flow_tph": 82.28, "top_temp_degC": 127.04, "lago_d86_95_degC": 245.12, "flow_offgas": 6.92504, "flow_lpg": 15.79, "flow_naphtha": 281.34, "flow_kero": 82.3, "flow_lago": 433.95, "flow_residue": 1009.91},
    {"rco_rec_360": 5.9, "flow_rate": 1815.57, "crude_density": 865.92, "crude_api": 31.8937, "cot_degC": 350.11, "flash_zone_p_kgcm2": 1.6, "stripping_steam_flow": 14.48, "top_pa": 305.66, "kero_pa_flow_tph": 286.26, "lago_pa_flow_tph": 67.36, "top_temp_degC": 122.63, "lago_d86_95_degC": 245.74, "flow_offgas": 6.16921, "flow_lpg": 15.66, "flow_naphtha": 269.85, "flow_kero": 92.64, "flow_lago": 423.4, "flow_residue": 1007.85},
    {"rco_rec_360": 5.8, "flow_rate": 1923.78, "crude_density": 872.56, "crude_api": 30.6503, "cot_degC": 348.45, "flash_zone_p_kgcm2": 1.59, "stripping_steam_flow": 16.88, "top_pa": 296.33, "kero_pa_flow_tph": 330.92, "lago_pa_flow_tph": 74.78, "top_temp_degC": 124.69, "lago_d86_95_degC": 244.55, "flow_offgas": 7.25928, "flow_lpg": 16.6, "flow_naphtha": 297.13, "flow_kero": 70.69, "flow_lago": 454.13, "flow_residue": 1077.97},
    {"rco_rec_360": 6.5, "flow_rate": 1783.05, "crude_density": 860.31, "crude_api": 32.9591, "cot_degC": 347.0, "flash_zone_p_kgcm2": 1.62, "stripping_steam_flow": 14.0, "top_pa": 306.92, "kero_pa_flow_tph": 284.97, "lago_pa_flow_tph": 68.47, "top_temp_degC": 127.98, "lago_d86_95_degC": 247.48, "flow_offgas": 7.33172, "flow_lpg": 15.38, "flow_naphtha": 307.07, "flow_kero": 92.33, "flow_lago": 412.56, "flow_residue": 948.38},
    {"rco_rec_360": 5.8, "flow_rate": 1907.71, "crude_density": 869.98, "crude_api": 31.1312, "cot_degC": 348.58, "flash_zone_p_kgcm2": 1.61, "stripping_steam_flow": 15.79, "top_pa": 308.32, "kero_pa_flow_tph": 294.16, "lago_pa_flow_tph": 67.67, "top_temp_degC": 126.75, "lago_d86_95_degC": 248.21, "flow_offgas": 9.01265, "flow_lpg": 16.46, "flow_naphtha": 323.6, "flow_kero": 91.71, "flow_lago": 425.73, "flow_residue": 1041.2},
    {"rco_rec_360": 6.1, "flow_rate": 1891.16, "crude_density": 869.33, "crude_api": 31.2528, "cot_degC": 346.76, "flash_zone_p_kgcm2": 1.66, "stripping_steam_flow": 15.0, "top_pa": 320.96, "kero_pa_flow_tph": 309.95, "lago_pa_flow_tph": 70.64, "top_temp_degC": 126.21, "lago_d86_95_degC": 246.47, "flow_offgas": 8.96795, "flow_lpg": 16.31, "flow_naphtha": 314.58, "flow_kero": 91.91, "flow_lago": 424.55, "flow_residue": 1034.84},
    {"rco_rec_360": 2.6, "flow_rate": 1823.71, "crude_density": 866.97, "crude_api": 31.6958, "cot_degC": 346.35, "flash_zone_p_kgcm2": 1.64, "stripping_steam_flow": 15.31, "top_pa": 272.14, "kero_pa_flow_tph": 305.69, "lago_pa_flow_tph": 71.41, "top_temp_degC": 123.81, "lago_d86_95_degC": 240.05, "flow_offgas": 7.34009, "flow_lpg": 15.73, "flow_naphtha": 270.23, "flow_kero": 63.15, "flow_lago": 440.86, "flow_residue": 1026.4},
    {"rco_rec_360": 7.1, "flow_rate": 1809.02, "crude_density": 871.85, "crude_api": 30.7823, "cot_degC": 346.8, "flash_zone_p_kgcm2": 1.63, "stripping_steam_flow": 15.2, "top_pa": 250.75, "kero_pa_flow_tph": 273.53, "lago_pa_flow_tph": 65.0, "top_temp_degC": 123.09, "lago_d86_95_degC": 238.26, "flow_offgas": 7.3813, "flow_lpg": 15.61, "flow_naphtha": 277.21, "flow_kero": 61.44, "flow_lago": 421.22, "flow_residue": 1026.16},
    {"rco_rec_360": 7.5, "flow_rate": 1924.04, "crude_density": 869.46, "crude_api": 31.2284, "cot_degC": 347.65, "flash_zone_p_kgcm2": 1.69, "stripping_steam_flow": 15.5, "top_pa": 264.08, "kero_pa_flow_tph": 277.88, "lago_pa_flow_tph": 66.84, "top_temp_degC": 123.88, "lago_d86_95_degC": 242.58, "flow_offgas": 8.08068, "flow_lpg": 16.6, "flow_naphtha": 275.13, "flow_kero": 118.97, "flow_lago": 429.69, "flow_residue": 1075.57},
    {"rco_rec_360": 2.9, "flow_rate": 1916.36, "crude_density": 869.09, "crude_api": 31.2977, "cot_degC": 347.785, "flash_zone_p_kgcm2": 1.7, "stripping_steam_flow": 17.24, "top_pa": 243.1, "kero_pa_flow_tph": 246.33, "lago_pa_flow_tph": 64.99, "top_temp_degC": 126.08, "lago_d86_95_degC": 243.61, "flow_offgas": 7.7656, "flow_lpg": 16.53, "flow_naphtha": 308.64, "flow_kero": 106.57, "flow_lago": 418.92, "flow_residue": 1057.93},
    {"rco_rec_360": 8.8, "flow_rate": 1888.39, "crude_density": 865.99, "crude_api": 31.8805, "cot_degC": 348.38, "flash_zone_p_kgcm2": 1.7, "stripping_steam_flow": 15.36, "top_pa": 270.87, "kero_pa_flow_tph": 274.94, "lago_pa_flow_tph": 70.92, "top_temp_degC": 127.98, "lago_d86_95_degC": 242.7, "flow_offgas": 7.76686, "flow_lpg": 16.29, "flow_naphtha": 304.22, "flow_kero": 105.65, "flow_lago": 428.46, "flow_residue": 1026.0},
    {"rco_rec_360": 8.1, "flow_rate": 1877.07, "crude_density": 864.75, "crude_api": 32.1147, "cot_degC": 348.76, "flash_zone_p_kgcm2": 1.71, "stripping_steam_flow": 15.33, "top_pa": 222.34, "kero_pa_flow_tph": 244.15, "lago_pa_flow_tph": 69.14, "top_temp_degC": 126.21, "lago_d86_95_degC": 239.98, "flow_offgas": 9.29921, "flow_lpg": 16.19, "flow_naphtha": 290.68, "flow_kero": 100.01, "flow_lago": 419.31, "flow_residue": 1041.58},
    {"rco_rec_360": 6.9, "flow_rate": 1894.09, "crude_density": 869.8, "crude_api": 31.1648, "cot_degC": 348.4, "flash_zone_p_kgcm2": 1.71, "stripping_steam_flow": 15.41, "top_pa": 240.99, "kero_pa_flow_tph": 251.91, "lago_pa_flow_tph": 65.32, "top_temp_degC": 125.13, "lago_d86_95_degC": 239.91, "flow_offgas": 8.54171, "flow_lpg": 16.34, "flow_naphtha": 267.84, "flow_kero": 108.54, "flow_lago": 424.86, "flow_residue": 1067.97},
    {"rco_rec_360": 5.6, "flow_rate": 1603.78, "crude_density": 867.16, "crude_api": 31.66, "cot_degC": 348.42, "flash_zone_p_kgcm2": 1.64, "stripping_steam_flow": 14.66, "top_pa": 148.67, "kero_pa_flow_tph": 170.24, "lago_pa_flow_tph": 67.11, "top_temp_degC": 126.49, "lago_d86_95_degC": 228.94, "flow_offgas": 7.84643, "flow_lpg": 13.84, "flow_naphtha": 221.86, "flow_kero": 76.2, "flow_lago": 361.13, "flow_residue": 922.9},
    {"rco_rec_360": 10.1, "flow_rate": 1791.49, "crude_density": 863.14, "crude_api": 32.4199, "cot_degC": 346.22, "flash_zone_p_kgcm2": 1.89, "stripping_steam_flow": 13.78, "top_pa": 293.69, "kero_pa_flow_tph": 229.72, "lago_pa_flow_tph": 69.89, "top_temp_degC": 123.53, "lago_d86_95_degC": 239.23, "flow_offgas": 6.20066, "flow_lpg": 15.45, "flow_naphtha": 283.52, "flow_kero": 74.97, "flow_lago": 400.49, "flow_residue": 1010.86},
    {"rco_rec_360": 12.6, "flow_rate": 1753.8, "crude_density": 860.41, "crude_api": 32.94, "cot_degC": 345.145, "flash_zone_p_kgcm2": 1.89, "stripping_steam_flow": 13.1, "top_pa": 177.65, "kero_pa_flow_tph": 203.52, "lago_pa_flow_tph": 67.66, "top_temp_degC": 126.28, "lago_d86_95_degC": 235.89, "flow_offgas": 7.86363, "flow_lpg": 15.13, "flow_naphtha": 268.71, "flow_kero": 90.4, "flow_lago": 392.54, "flow_residue": 979.16},
    {"rco_rec_360": 12.7, "flow_rate": 1682.39, "crude_density": 851.86, "crude_api": 34.5905, "cot_degC": 339.66, "flash_zone_p_kgcm2": 1.71, "stripping_steam_flow": 11.51, "top_pa": 164.71, "kero_pa_flow_tph": 204.35, "lago_pa_flow_tph": 67.85, "top_temp_degC": 122.64, "lago_d86_95_degC": 233.72, "flow_offgas": 6.15007, "flow_lpg": 14.51, "flow_naphtha": 259.52, "flow_kero": 105.02, "flow_lago": 381.77, "flow_residue": 915.42},
    {"rco_rec_360": 9.9, "flow_rate": 1802.02, "crude_density": 854.23, "crude_api": 34.1297, "cot_degC": 343.975, "flash_zone_p_kgcm2": 1.81, "stripping_steam_flow": 11.1, "top_pa": 170.09, "kero_pa_flow_tph": 212.59, "lago_pa_flow_tph": 63.27, "top_temp_degC": 125.0, "lago_d86_95_degC": 234.81, "flow_offgas": 6.03914, "flow_lpg": 15.55, "flow_naphtha": 237.01, "flow_kero": 107.79, "flow_lago": 392.51, "flow_residue": 1043.12},
    {"rco_rec_360": 9.4, "flow_rate": 1749.55, "crude_density": 848.53, "crude_api": 35.2423, "cot_degC": 340.85, "flash_zone_p_kgcm2": 1.79, "stripping_steam_flow": 10.3, "top_pa": 162.44, "kero_pa_flow_tph": 187.12, "lago_pa_flow_tph": 65.72, "top_temp_degC": 125.95, "lago_d86_95_degC": 235.07, "flow_offgas": 5.50938, "flow_lpg": 15.09, "flow_naphtha": 261.84, "flow_kero": 99.92, "flow_lago": 379.95, "flow_residue": 987.24},
    {"rco_rec_360": 19.2, "flow_rate": 1724.17, "crude_density": 857.19, "crude_api": 33.5577, "cot_degC": 344.79, "flash_zone_p_kgcm2": 1.8, "stripping_steam_flow": 10.7, "top_pa": 151.15, "kero_pa_flow_tph": 175.88, "lago_pa_flow_tph": 65.01, "top_temp_degC": 121.36, "lago_d86_95_degC": 232.02, "flow_offgas": 5.81373, "flow_lpg": 14.87, "flow_naphtha": 240.01, "flow_kero": 93.84, "flow_lago": 360.31, "flow_residue": 1009.33},
    {"rco_rec_360": 11.6, "flow_rate": 1721.16, "crude_density": 865.24, "crude_api": 32.0221, "cot_degC": 342.045, "flash_zone_p_kgcm2": 1.89, "stripping_steam_flow": 12.66, "top_pa": 224.31, "kero_pa_flow_tph": 152.9, "lago_pa_flow_tph": 62.51, "top_temp_degC": 125.41, "lago_d86_95_degC": 231.64, "flow_offgas": 4.74384, "flow_lpg": 14.85, "flow_naphtha": 220.64, "flow_kero": 87.83, "flow_lago": 358.65, "flow_residue": 1034.45},
    {"rco_rec_360": 6.3, "flow_rate": 1447.19, "crude_density": 858.26, "crude_api": 33.352, "cot_degC": 350.175, "flash_zone_p_kgcm2": 1.82, "stripping_steam_flow": 13.83, "top_pa": 209.99, "kero_pa_flow_tph": 155.96, "lago_pa_flow_tph": 59.55, "top_temp_degC": 123.98, "lago_d86_95_degC": 231.67, "flow_offgas": 3.88141, "flow_lpg": 12.48, "flow_naphtha": 209.51, "flow_kero": 85.38, "flow_lago": 344.82, "flow_residue": 791.12},
    {"rco_rec_360": 8.4, "flow_rate": 1702.47, "crude_density": 864.5, "crude_api": 32.1621, "cot_degC": 344.67, "flash_zone_p_kgcm2": 1.96, "stripping_steam_flow": 11.71, "top_pa": 200.83, "kero_pa_flow_tph": 139.06, "lago_pa_flow_tph": 62.45, "top_temp_degC": 123.79, "lago_d86_95_degC": 234.29, "flow_offgas": 4.5012, "flow_lpg": 14.69, "flow_naphtha": 299.85, "flow_kero": 59.46, "flow_lago": 360.48, "flow_residue": 963.49},
    {"rco_rec_360": 9.3, "flow_rate": 1799.49, "crude_density": 853.65, "crude_api": 34.2422, "cot_degC": 345.55, "flash_zone_p_kgcm2": 1.91, "stripping_steam_flow": 11.0, "top_pa": 250.0, "kero_pa_flow_tph": 184.41, "lago_pa_flow_tph": 61.55, "top_temp_degC": 126.85, "lago_d86_95_degC": 240.4, "flow_offgas": 5.07258, "flow_lpg": 15.52, "flow_naphtha": 321.58, "flow_kero": 78.88, "flow_lago": 399.6, "flow_residue": 978.84},
    {"rco_rec_360": 8.3, "flow_rate": 1820.09, "crude_density": 860.07, "crude_api": 33.005, "cot_degC": 346.7, "flash_zone_p_kgcm2": 1.79, "stripping_steam_flow": 14.37, "top_pa": 265.94, "kero_pa_flow_tph": 158.06, "lago_pa_flow_tph": 60.02, "top_temp_degC": 126.88, "lago_d86_95_degC": 242.06, "flow_offgas": 5.4447, "flow_lpg": 15.7, "flow_naphtha": 312.8, "flow_kero": 70.15, "flow_lago": 395.53, "flow_residue": 1020.47},
    {"rco_rec_360": 9.7, "flow_rate": 1730.08, "crude_density": 855.59, "crude_api": 33.8664, "cot_degC": 345.985, "flash_zone_p_kgcm2": 1.83, "stripping_steam_flow": 12.3, "top_pa": 200.0, "kero_pa_flow_tph": 165.82, "lago_pa_flow_tph": 60.01, "top_temp_degC": 126.52, "lago_d86_95_degC": 240.03, "flow_offgas": 5.51603, "flow_lpg": 14.92, "flow_naphtha": 275.51, "flow_kero": 94.14, "flow_lago": 367.08, "flow_residue": 972.91},
    {"rco_rec_360": 9.9, "flow_rate": 1717.48, "crude_density": 851.68, "crude_api": 34.6256, "cot_degC": 346.95, "flash_zone_p_kgcm2": 1.91, "stripping_steam_flow": 11.48, "top_pa": 239.7, "kero_pa_flow_tph": 177.06, "lago_pa_flow_tph": 59.99, "top_temp_degC": 127.86, "lago_d86_95_degC": 242.83, "flow_offgas": 5.05891, "flow_lpg": 14.82, "flow_naphtha": 268.43, "flow_kero": 89.62, "flow_lago": 377.69, "flow_residue": 961.86},
    {"rco_rec_360": 7.3, "flow_rate": 1639.29, "crude_density": 865.46, "crude_api": 31.9805, "cot_degC": 346.98, "flash_zone_p_kgcm2": 1.72, "stripping_steam_flow": 13.27, "top_pa": 240.02, "kero_pa_flow_tph": 147.44, "lago_pa_flow_tph": 60.26, "top_temp_degC": 121.77, "lago_d86_95_degC": 235.55, "flow_offgas": 6.0964, "flow_lpg": 14.14, "flow_naphtha": 236.83, "flow_kero": 99.43, "flow_lago": 351.11, "flow_residue": 931.68},
    {"rco_rec_360": 9.1, "flow_rate": 1919.58, "crude_density": 866.82, "crude_api": 31.724, "cot_degC": 353.995, "flash_zone_p_kgcm2": 1.48, "stripping_steam_flow": 14.36, "top_pa": 475.15, "kero_pa_flow_tph": 511.96, "lago_pa_flow_tph": 143.25, "top_temp_degC": 119.01, "lago_d86_95_degC": 247.86, "flow_offgas": 3.7729, "flow_lpg": 16.56, "flow_naphtha": 309.55, "flow_kero": 66.37, "flow_lago": 510.31, "flow_residue": 1013.02},
    {"rco_rec_360": 8.0, "flow_rate": 1831.34, "crude_density": 865.58, "crude_api": 31.9579, "cot_degC": 351.035, "flash_zone_p_kgcm2": 1.44, "stripping_steam_flow": 14.94, "top_pa": 294.5, "kero_pa_flow_tph": 328.72, "lago_pa_flow_tph": 111.46, "top_temp_degC": 128.42, "lago_d86_95_degC": 240.17, "flow_offgas": 4.112, "flow_lpg": 15.8, "flow_naphtha": 316.11, "flow_kero": 61.55, "flow_lago": 435.68, "flow_residue": 998.09}
]


def get_demo_dataframe():
    return pd.DataFrame(EXCEL_RECORDS)

# ==============================================================================
# GITHUB CONTINUOUS SYNC & CONTAINER REHYDRATION
# ==============================================================================
def sync_file_to_github(local_file_path, repo_file_path, commit_message="Auto-sync from Streamlit App"):
    if "GITHUB_TOKEN" not in st.secrets or "GITHUB_REPO" not in st.secrets:
        return False, "GITHUB_TOKEN or GITHUB_REPO not defined in Streamlit secrets."
    token = st.secrets["GITHUB_TOKEN"]
    repo_name = st.secrets["GITHUB_REPO"]
    try:
        g = Github(token)
        repo = g.get_repo(repo_name)
        branch = st.secrets.get("GITHUB_BRANCH", repo.default_branch)
        with open(local_file_path, "rb") as f:
            content = f.read()
        try:
            existing_file = repo.get_contents(repo_file_path, ref=branch)
            repo.update_file(path=repo_file_path, message=commit_message, content=content, sha=existing_file.sha, branch=branch)
        except GithubException as e:
            if e.status == 404:
                repo.create_file(path=repo_file_path, message=commit_message, content=content, branch=branch)
            else:
                raise e
        return True, "Synced"
    except Exception as err:
        return False, str(err)

def rehydrate_from_github():
    if "GITHUB_TOKEN" not in st.secrets or "GITHUB_REPO" not in st.secrets:
        return
    token = st.secrets["GITHUB_TOKEN"]
    repo_name = st.secrets["GITHUB_REPO"]
    try:
        g = Github(token)
        repo = g.get_repo(repo_name)
        branch = st.secrets.get("GITHUB_BRANCH", repo.default_branch)
        try:
            db_content = repo.get_contents(DB_PATH, ref=branch)
            with open(DB_PATH, "wb") as f:
                f.write(db_content.decoded_content)
        except Exception:
            pass
        try:
            models_folder = repo.get_contents("models", ref=branch)
            for file_item in models_folder:
                if file_item.name.endswith(".pkl") and not os.path.exists(file_item.path):
                    with open(file_item.path, "wb") as f:
                        f.write(file_item.decoded_content)
        except Exception:
            pass
    except Exception as e:
        print(f"Rehydration note: {e}")

if "rehydrated" not in st.session_state:
    rehydrate_from_github()
    st.session_state["rehydrated"] = True

# ==============================================================================
# DATABASE & ACCESS CONTROL LAYER
# ==============================================================================
def get_db_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db_connection()
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users (username TEXT PRIMARY KEY, password_hash TEXT, role TEXT)''')
    c.execute('''CREATE TABLE IF NOT EXISTS access_logs (id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT, login_time TIMESTAMP, ip_address TEXT, city TEXT, region TEXT, country TEXT)''')
    c.execute('''CREATE TABLE IF NOT EXISTS protected_models (id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT, model_tag TEXT, model_path TEXT, training_rows INTEGER, created_at TIMESTAMP)''')
    c.execute('''CREATE TABLE IF NOT EXISTS simulation_history (id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT, timestamp TIMESTAMP, inputs_json TEXT, outputs_json TEXT)''')
    c.execute('''CREATE TABLE IF NOT EXISTS calibrated_physics_slopes (parameter_name TEXT PRIMARY KEY, slope_value REAL, updated_at TIMESTAMP)''')
    
    defaults = [
        ('cot_degc', -0.140),
        ('cot_avg_degc', -0.140),
        ('stripping_steam_flow', -0.350),
        ('flash_zone_p_kgcm2', 1.850),
        ('crude_api', -0.120),
        ('crude_flow', 0.0),
        ('flow_rate', 0.0)
    ]
    for param, val in defaults:
        c.execute("INSERT OR IGNORE INTO calibrated_physics_slopes VALUES (?, ?, ?)", (param, val, datetime.now()))

    admin_pw = hashlib.sha256("Admin@123".encode()).hexdigest()
    user_pw = hashlib.sha256("User@123".encode()).hexdigest()
    c.execute("INSERT OR REPLACE INTO users VALUES (?, ?, ?)", ("admin", admin_pw, "admin"))
    c.execute("INSERT OR REPLACE INTO users VALUES (?, ?, ?)", ("engineer1", user_pw, "user"))
    conn.commit()
    conn.close()

init_db()

def get_calibrated_slopes():
    conn = get_db_connection()
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS calibrated_physics_slopes (
            parameter_name TEXT PRIMARY KEY,
            slope_value REAL,
            updated_at TIMESTAMP
        )
    ''')
    defaults = [
        ('cot_degc', -0.140),
        ('cot_avg_degc', -0.140),
        ('stripping_steam_flow', -0.350),
        ('flash_zone_p_kgcm2', 1.850),
        ('crude_api', -0.120),
        ('crude_flow', 0.0),
        ('flow_rate', 0.0)
    ]
    for param, val in defaults:
        c.execute("INSERT OR IGNORE INTO calibrated_physics_slopes VALUES (?, ?, ?)", (param, val, datetime.now()))
    conn.commit()
    c.execute("SELECT parameter_name, slope_value FROM calibrated_physics_slopes")
    rows = c.fetchall()
    conn.close()
    return {row[0]: float(row[1]) for row in rows} if rows else DEFAULT_RCO_SLOPES

def match_physics_slope(col_name, active_slopes):
    """Matches any COT, steam, pressure, or API column variant to its calibrated physical slope."""
    c_low = col_name.strip().lower()
    if c_low in active_slopes:
        return active_slopes[c_low], c_low
    if "cot" in c_low or ("temp" in c_low and "top" not in c_low):
        return active_slopes.get("cot_avg_degc", active_slopes.get("cot_degc", -0.14)), "cot_avg_degc"
    if "steam" in c_low:
        return active_slopes.get("stripping_steam_flow", -0.35), "stripping_steam_flow"
    if "p_kgcm2" in c_low or "pres" in c_low:
        return active_slopes.get("flash_zone_p_kgcm2", 1.85), "flash_zone_p_kgcm2"
    if "api" in c_low:
        return active_slopes.get("crude_api", -0.12), "crude_api"
    return 0.0, None

def update_physics_slopes_from_lab(input_dict, bounds_dict, y_pred, y_lab, learning_rate=0.10):
    current_slopes = get_calibrated_slopes()
    error = y_lab - y_pred
    updated = False
    conn = get_db_connection()
    c = conn.cursor()
    for col, val in input_dict.items():
        if col in bounds_dict:
            curr_s, canonical_key = match_physics_slope(col, current_slopes)
            if canonical_key is None:
                continue
            b_min, b_max = bounds_dict[col]
            delta = (val - b_max) if val > b_max else ((val - b_min) if val < b_min else 0.0)
            if abs(delta) > 1e-3:
                new_s = curr_s + learning_rate * (error / delta)
                if "cot" in canonical_key:
                    new_s = np.clip(new_s, -0.35, -0.02)
                elif "steam" in canonical_key:
                    new_s = np.clip(new_s, -0.80, -0.08)
                elif "p_kgcm2" in canonical_key:
                    new_s = np.clip(new_s, 0.50, 3.50)
                elif "api" in canonical_key:
                    new_s = np.clip(new_s, -0.30, -0.02)
                c.execute("INSERT OR REPLACE INTO calibrated_physics_slopes VALUES (?, ?, ?)", (canonical_key, float(new_s), datetime.now()))
                current_slopes[canonical_key] = float(new_s)
                updated = True
    conn.commit()
    conn.close()
    if updated:
        sync_file_to_github(DB_PATH, DB_PATH, "Auto-sync: Calibrated physical slopes from lab feedback")
    return current_slopes

def verify_login(username, password):
    clean_u = username.strip().lower()
    clean_p = password.strip()
    conn = get_db_connection()
    c = conn.cursor()
    c.execute("SELECT role FROM users WHERE username = ? AND password_hash = ?", 
              (clean_u, hashlib.sha256(clean_p.encode()).hexdigest()))
    row = c.fetchone()
    conn.close()
    return row["role"] if row else None

def create_client_user(new_username, plain_password):
    clean_u = new_username.strip().lower()
    clean_p = plain_password.strip()
    p_hash = hashlib.sha256(clean_p.encode()).hexdigest()
    conn = get_db_connection()
    c = conn.cursor()
    try:
        c.execute("INSERT INTO users (username, password_hash, role) VALUES (?, ?, 'user')", (clean_u, p_hash))
        conn.commit()
        success = True
        msg = f"Client account `{clean_u}` created successfully."
    except sqlite3.IntegrityError:
        success = False
        msg = f"Username `{clean_u}` already exists."
    conn.close()
    if success:
        sync_file_to_github(DB_PATH, DB_PATH, f"Auto-sync: Created client user {clean_u}")
    return success, msg

def reset_client_password(target_username, new_plain_password):
    p_hash = hashlib.sha256(new_plain_password.strip().encode()).hexdigest()
    conn = get_db_connection()
    conn.execute("UPDATE users SET password_hash = ? WHERE username = ?", (p_hash, target_username))
    conn.commit()
    conn.close()
    sync_file_to_github(DB_PATH, DB_PATH, f"Auto-sync: Reset password for {target_username}")

def delete_client_user(target_username):
    conn = get_db_connection()
    conn.execute("DELETE FROM users WHERE username = ?", (target_username,))
    conn.execute("DELETE FROM protected_models WHERE username = ?", (target_username,))
    conn.execute("DELETE FROM simulation_history WHERE username = ?", (target_username,))
    conn.commit()
    conn.close()
    sync_file_to_github(DB_PATH, DB_PATH, f"Auto-sync: Deleted user {target_username}")

def get_visitor_geo():
    try:
        res = requests.get("https://ipapi.co/json/", timeout=2.5).json()
        return {
            "ip": res.get("ip", "Local/VPN"),
            "city": res.get("city", "Unknown"),
            "region": res.get("region", "Unknown"),
            "country": res.get("country_name", "Unknown")
        }
    except Exception:
        return {"ip": "127.0.0.1", "city": "Internal", "region": "Internal", "country": "Internal"}

def log_login_event(username):
    geo = get_visitor_geo()
    conn = get_db_connection()
    conn.execute('''
        INSERT INTO access_logs (username, login_time, ip_address, city, region, country)
        VALUES (?, ?, ?, ?, ?, ?)
    ''', (username, datetime.now(), geo["ip"], geo["city"], geo["region"], geo["country"]))
    conn.commit()
    conn.close()
    sync_file_to_github(DB_PATH, DB_PATH, f"Auto-sync: Login log for {username}")

# ==============================================================================
# PHYSICS-INFORMED ENGINE (NATIVE SERIALIZABLE FUNCTIONS - NO PICKLE ERRORS)
# ==============================================================================
def density_to_api(density_val):
    sg = density_val / 1000.0 if density_val > 10.0 else density_val
    if sg <= 0:
        return 30.0
    return (141.5 / sg) - 131.5

def softmax(x):
    e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e_x / np.sum(e_x, axis=-1, keepdims=True)

def align_df_to_scaler(scaler, X_df, baseline_stats):
    if hasattr(scaler, "feature_names_in_"):
        expected_cols = list(scaler.feature_names_in_)
        aligned_df = pd.DataFrame(index=X_df.index)
        for col in expected_cols:
            if col in X_df.columns:
                aligned_df[col] = X_df[col]
            else:
                match = [c for c in X_df.columns if c.strip().lower().replace(" ", "_") == col.strip().lower().replace(" ", "_")]
                if match:
                    aligned_df[col] = X_df[match[0]]
                else:
                    aligned_df[col] = baseline_stats.get(f'mean_{col}', 0.0)
        return aligned_df[expected_cols]
    return X_df

def predict_yields_with_physics(yield_dict, X_df):
    scaler = yield_dict['scaler']
    ml_model = yield_dict['ml_model']
    linear_reg = yield_dict['linear_reg']
    flow_targets = yield_dict['flow_targets']
    baseline_stats = yield_dict['baseline_stats']

    X_eval = align_df_to_scaler(scaler, X_df, baseline_stats)
    X_scaled = scaler.transform(X_eval)
    ml_preds = ml_model.predict(X_scaled)
    linear_preds = softmax(linear_reg.predict(X_scaled))
    base_yields = 0.70 * ml_preds + 0.30 * linear_preds

    # Use bulk COT_avg if present in X_eval, otherwise fall back to cot_degC
    cot_avg_candidates = [c for c in X_eval.columns if 'cot' in c.lower() and 'avg' in c.lower()]
    if cot_avg_candidates:
        cot = X_eval[cot_avg_candidates[0]].values
    elif 'cot_degC' in X_eval:
        cot = X_eval['cot_degC'].values
    else:
        cot = baseline_stats['mean_cot']

    fzp = X_eval['flash_zone_p_kgcm2'].values if 'flash_zone_p_kgcm2' in X_eval else baseline_stats['mean_p']
    steam = X_eval['stripping_steam_flow'].values if 'stripping_steam_flow' in X_eval else baseline_stats['mean_steam']
    api = X_eval['crude_api'].values if 'crude_api' in X_eval else baseline_stats.get('mean_api', 34.0)

    delta_severity = (
        (cot - baseline_stats['mean_cot'])
        - 16.5 * (fzp - baseline_stats['mean_p'])
        + 0.55 * (steam - baseline_stats['mean_steam'])
        + 0.85 * (api - baseline_stats.get('mean_api', 34.0))
    )

    # Calibrated inflection knee for the ±15 °C sweep: tau = 6.0 brings asymptotic plateau into view
    non_linear_severity = 10.0 * np.tanh(delta_severity / 6.0)

    delta_residue = -0.00320 * non_linear_severity
    delta_lago = 0.00295 * non_linear_severity

    # Compositional "Dumbbell Blend" shift if crude percentage columns are present
    blend_cols = [c for c in X_eval.columns if any(k in c.lower() for k in ['_pct', 'blend', 'mix', 'comp']) and 'rec_360' not in c.lower()]
    comp_shift_naphtha = np.zeros(len(X_eval))
    comp_shift_lago = np.zeros(len(X_eval))
    comp_shift_residue = np.zeros(len(X_eval))

    if blend_cols:
        blend_matrix = X_eval[blend_cols].values / 100.0
        blend_spread = 1.0 - np.sum(blend_matrix ** 2, axis=1)
        comp_shift_naphtha = 0.012 * blend_spread
        comp_shift_residue = 0.010 * blend_spread
        comp_shift_lago = -0.022 * blend_spread

    final_yields = base_yields.copy()
    for i, col in enumerate(flow_targets):
        if col == 'flow_residue':
            final_yields[:, i] = base_yields[:, i] + delta_residue + comp_shift_residue
        elif 'lago' in col or 'ago' in col:
            final_yields[:, i] = base_yields[:, i] + delta_lago + comp_shift_lago
        elif 'naphtha' in col:
            final_yields[:, i] = base_yields[:, i] + comp_shift_naphtha
        else:
            final_yields[:, i] = base_yields[:, i]

        min_b, max_b = YIELD_BOUNDS.get(col, (0.0005, 0.90))
        final_yields[:, i] = np.clip(final_yields[:, i], min_b, max_b)

    return final_yields / np.sum(final_yields, axis=1, keepdims=True)

# ==============================================================================
# HISTGRADIENTBOOSTING RCO ENGINE
# ==============================================================================
def build_and_fit_rco_model(X, y):
    feature_names = list(X.columns)
    constraints = []
    bounds = {}
    for col in feature_names:
        bounds[col] = (float(X[col].min()), float(X[col].max()))
        c = col.lower()
        if "cot" in c or "temp" in c:
            constraints.append(-1)
        elif "steam" in c:
            constraints.append(-1)
        elif "p_kgcm2" in c or "pres" in c:
            constraints.append(1)
        else:
            constraints.append(0)

    model = HistGradientBoostingRegressor(
        max_iter=160,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=2,
        l2_regularization=1.5,
        monotonic_cst=constraints,
        random_state=42
    )
    model.fit(X, y)
    r2 = float(r2_score(y, model.predict(X)))
    return model, feature_names, bounds, r2

def predict_rco_with_physics_anchor(model, feature_names, bounds, X_df):
    active_slopes = get_calibrated_slopes()

    aligned_df = pd.DataFrame(index=X_df.index)
    for col in feature_names:
        if col in X_df.columns:
            aligned_df[col] = X_df[col]
        else:
            match = [c for c in X_df.columns if c.strip().lower().replace(" ", "_") == col.strip().lower().replace(" ", "_")]
            if match:
                aligned_df[col] = X_df[match[0]]
            elif col in bounds:
                aligned_df[col] = (bounds[col][0] + bounds[col][1]) / 2.0
            else:
                aligned_df[col] = 0.0

    X_eval = aligned_df[feature_names].copy().reset_index(drop=True)
    tree_preds = model.predict(X_eval)
    final_preds = []

    for idx, row in X_eval.iterrows():
        dist_sq = 0.0
        clamped_row = row.copy()
        physics_delta = 0.0

        for col in feature_names:
            val = row[col]
            b_min, b_max = bounds.get(col, (val, val))
            span = max(b_max - b_min, 1e-4)
            slope, _ = match_physics_slope(col, active_slopes)

            # Enforce physical sensitivity in under-stripped / low-COT extrapolation regimes
            if "cot" in col.lower():
                slope = min(slope, -0.14)
            elif "steam" in col.lower():
                slope = min(slope, -0.35)

            if val > b_max:
                excursion = val - b_max
                norm_exc = excursion / span
                dist_sq += norm_exc ** 2
                clamped_row[col] = b_max
                physics_delta += slope * excursion * (1.0 + 0.35 * norm_exc)
            elif val < b_min:
                excursion = val - b_min  # negative when below minimum
                norm_exc = abs(excursion) / span
                dist_sq += norm_exc ** 2
                clamped_row[col] = b_min
                # Non-linear carry-under acceleration as COT/steam drop into under-stripped regime (12-14 vol%)
                physics_delta += slope * excursion * (1.0 + 0.45 * norm_exc)

        w_physics = 1.0 - np.exp(-2.5 * dist_sq)
        boundary_pred = model.predict(pd.DataFrame([clamped_row]))[0]
        physics_extrapolation = boundary_pred + physics_delta
        pred = (1.0 - w_physics) * tree_preds[idx] + w_physics * physics_extrapolation
        final_preds.append(np.clip(pred, 1.5, 22.0))

    return np.array(final_preds)

# ==============================================================================
# DEFAULT MODEL INITIALIZATION (ROBUST SCIKIT-LEARN DICTIONARY SERIALIZATION)
# ==============================================================================
def train_default_guest_model_if_missing():
    needs_retrain = False
    if not os.path.exists(GUEST_MODEL_FILE):
        needs_retrain = True
    else:
        try:
            test_pipe = joblib.load(GUEST_MODEL_FILE)
            if (
                "rco_model" not in test_pipe 
                or "rco_bounds" not in test_pipe
                or "yield_model_dict" not in test_pipe
                or "flow_lpg" not in test_pipe.get("flow_targets", [])
            ):
                needs_retrain = True
        except Exception:
            needs_retrain = True

    if needs_retrain:
        df = get_demo_dataframe()
        s_col = 'sulphur_wt_pct' if 'sulphur_wt_pct' in df.columns else ('sulfur_wt_pct' if 'sulfur_wt_pct' in df.columns else None)
        crude_tag = 'flow_rate' if 'flow_rate' in df.columns else 'crude_flow'
        
        input_cols = [crude_tag, 'crude_api', 'cot_degC', 'flash_zone_p_kgcm2', 'stripping_steam_flow']
        if s_col:
            input_cols.insert(2, s_col)

        flow_cols = ['flow_offgas', 'flow_lpg', 'flow_naphtha', 'flow_kero', 'flow_lago', 'flow_residue']
        state_cols = ['top_temp_degC', 'lago_d86_95_degC', 'top_pa', 'kero_pa_flow_tph', 'lago_pa_flow_tph']

        yield_targets = df[flow_cols].div(df[crude_tag], axis=0)
        baseline_stats = {
            'mean_cot': float(df['cot_degC'].mean()),
            'mean_p': float(df['flash_zone_p_kgcm2'].mean()),
            'mean_steam': float(df['stripping_steam_flow'].mean()),
            'mean_api': float(df['crude_api'].mean()),
            'mean_rco_rec_360': float(df['rco_rec_360'].mean())
        }

        scaler_yields = StandardScaler()
        X_scaled = scaler_yields.fit_transform(df[input_cols])
        
        ml_yield_model = MultiOutputRegressor(LGBMRegressor(n_estimators=300, learning_rate=0.03, random_state=42))
        ml_yield_model.fit(X_scaled, yield_targets)
        
        logits = np.log(np.clip(yield_targets.values, 1e-4, 1.0))
        linear_reg = Ridge(alpha=1.0)
        linear_reg.fit(X_scaled, logits)

        yield_model_dict = {
            'scaler': scaler_yields,
            'ml_model': ml_yield_model,
            'linear_reg': linear_reg,
            'flow_targets': flow_cols,
            'baseline_stats': baseline_stats
        }

        scaler_states = StandardScaler()
        model_states = MultiOutputRegressor(LGBMRegressor(n_estimators=250, learning_rate=0.03, random_state=42))
        model_states.fit(scaler_states.fit_transform(df[input_cols]), df[state_cols])

        rco_model, rco_feats, rco_bounds, rco_r2 = build_and_fit_rco_model(df[input_cols], df['rco_rec_360'])

        pipeline = {
            "yield_model_dict": yield_model_dict,
            "rco_model": rco_model,
            "rco_feats": rco_feats,
            "rco_bounds": rco_bounds,
            "rco_r2": rco_r2,
            "model_states": model_states,
            "scaler_states": scaler_states,
            "input_cols": input_cols,
            "flow_targets": flow_cols,
            "state_targets": state_cols,
            "crude_col": crude_tag,
            "cot_estimator": None,
            "baseline_stats": baseline_stats,
            "training_rows": len(df),
            "last_known_inputs": df[input_cols].iloc[0].to_dict()
        }
        joblib.dump(pipeline, GUEST_MODEL_FILE)
        sync_file_to_github(GUEST_MODEL_FILE, GUEST_MODEL_FILE, "Auto-sync: Calibrated model with robust joblib architecture")

train_default_guest_model_if_missing()

# ==============================================================================
# SIDEBAR LOGIN & MULTI-TENANT GATEWAY
# ==============================================================================
if "authenticated" not in st.session_state:
    st.session_state["authenticated"] = False
    st.session_state["username"] = "Guest"
    st.session_state["role"] = "guest"

st.sidebar.markdown("""
    <div class="sidebar-brand">
        <div class="sidebar-brand-title">🛢️ CDU Digital Twin</div>
        <div class="sidebar-brand-sub">Hybrid Physics · 6-Cut Engine</div>
    </div>
""", unsafe_allow_html=True)

if not st.session_state["authenticated"]:
    with st.sidebar.expander("🔒 Member / Client Login"):
        login_user = st.text_input("Username")
        login_pass = st.text_input("Password", type="password")
        if st.button("Sign In"):
            role = verify_login(login_user, login_pass)
            if role:
                st.session_state["authenticated"] = True
                st.session_state["username"] = login_user.strip().lower()
                st.session_state["role"] = role
                log_login_event(login_user)
                st.rerun()
            else:
                st.error("Invalid username or password.")
else:
    st.sidebar.success(f"Logged in as: **{st.session_state['username']}** ({st.session_state['role'].upper()})")
    if st.sidebar.button("Log Out"):
        st.session_state["authenticated"] = False
        st.session_state["username"] = "Guest"
        st.session_state["role"] = "guest"
        st.rerun()

st.sidebar.markdown("---")
nav_options = [
    "1. Model Training & DCS Upload", 
    "2. Yield Prediction",
]

if st.session_state["authenticated"]:
    nav_options.append("3. Protected Workspace & History")

if st.session_state["role"] == "admin":
    nav_options.append("🛡️ Admin Audit & Telemetry")

page = st.sidebar.radio("Navigation", nav_options, index=1)

# ==============================================================================
# PAGE 1: SEPARATED TWO-STAGE MODEL TRAINING (STAGE 1A: COT RIDGE | STAGE 1B: YIELD & RCO)
# ==============================================================================
if page == "1. Model Training & DCS Upload":
    render_hero(
        "Two-Stage Model Calibration Pipeline",
        "⚙️ Column Data Ingestion & Model Training",
        "Train the 8-pass COT_max → COT_avg Ridge estimator independently on fresh DCS data, and train the 6-Cut Yield & RCO Digital Twin on lab-verified runs."
    )

    tab_cot_stage, tab_twin_stage = st.tabs([
        "🔥 1A. Train COT_max → COT_avg Model (Ridge)",
        "🎯 1B. Train Yield & RCO Digital Twin (6-Cut)"
    ])

    # --------------------------------------------------------------------------
    # TAB 1A: STANDALONE COT_MAX -> COT_AVG RIDGE TRAINING
    # --------------------------------------------------------------------------
    with tab_cot_stage:
        st.subheader("Stage 1: Furnace 8-Pass Bulk COT Estimator (Ridge)")
        st.markdown(
            "Upload a DCS historian Excel/CSV sheet containing **`COT_max`**, **`COT_avg`**, crude feed rate, and density/API. "
            "No lab RCO or product flow columns are required here—you can train this on your latest steady-state DCS operation."
        )

        cot_file = st.file_uploader(
            "Upload DCS Sheet for COT Calibration (CSV or Excel)",
            type=["csv", "xlsx"],
            key="cot_stage1_uploader"
        )

        if cot_file is not None:
            cot_raw_df = pd.read_csv(cot_file) if cot_file.name.endswith(".csv") else pd.read_excel(cot_file)
            if any("unnamed" in str(col).lower() for col in cot_raw_df.columns):
                cot_raw_df.columns = cot_raw_df.iloc[0].astype(str)
                cot_raw_df = cot_raw_df[1:].reset_index(drop=True)
            cot_raw_df.columns = [str(c).strip() for c in cot_raw_df.columns]
            cot_raw_df = cot_raw_df.loc[:, ~cot_raw_df.columns.duplicated()].copy().reset_index(drop=True)

            # Auto-calculate crude_api if only density/SG is present
            has_dens_c = any("dens" in str(c).lower() or "sg" in str(c).lower() for c in cot_raw_df.columns)
            if 'crude_api' not in cot_raw_df.columns and has_dens_c:
                d_cols = [c for c in cot_raw_df.columns if "dens" in str(c).lower() or "sg" in str(c).lower()]
                cot_raw_df['crude_api'] = pd.to_numeric(cot_raw_df[d_cols[0]], errors='coerce').apply(density_to_api)
                st.success(f"Calculated `crude_api` automatically from `{d_cols[0]}`.")

            st.info(f"📂 Loaded **`{cot_file.name}`** | Rows: **{len(cot_raw_df)}** | Columns: **{len(cot_raw_df.columns)}**")
            st.dataframe(cot_raw_df.head(5), use_container_width=True)

            cot_cols_list = list(cot_raw_df.columns)

            # Auto-detect columns
            det_cot_max = next((c for c in cot_cols_list if 'cot' in c.lower() and 'avg' not in c.lower() and 'average' not in c.lower()), cot_cols_list[0])
            det_cot_avg = next((c for c in cot_cols_list if 'cot' in c.lower() and ('avg' in c.lower() or 'average' in c.lower())), cot_cols_list[min(1, len(cot_cols_list)-1)])
            det_flow = next((c for c in cot_cols_list if any(k in c.lower() for k in ['flow_rate', 'crude_flow', 'feed_flow', 'crude_rate'])), None)
            if not det_flow:
                det_flow = next((c for c in cot_cols_list if any(k in c.lower() for k in ['flow', 'rate', 'feed']) and not any(ex in c.lower() for ex in ['_pa', 'offgas', 'lpg', 'naphtha', 'kero', 'lago', 'residue', 'steam'])), cot_cols_list[0])
            det_api = 'crude_api' if 'crude_api' in cot_cols_list else None

            s1_c1, s1_c2, s1_c3, s1_c4 = st.columns(4)
            s1_max_col = s1_c1.selectbox("COT Max Column", cot_cols_list, index=cot_cols_list.index(det_cot_max), key="s1_cot_max")
            s1_avg_col = s1_c2.selectbox("COT Average Column", cot_cols_list, index=cot_cols_list.index(det_cot_avg), key="s1_cot_avg")
            s1_flow_col = s1_c3.selectbox("Crude Feed Flow Column", cot_cols_list, index=cot_cols_list.index(det_flow), key="s1_flow")
            api_opts = ["None"] + cot_cols_list
            s1_api_col = s1_c4.selectbox("Crude API Column (Optional)", api_opts, index=api_opts.index(det_api) if det_api else 0, key="s1_api")

            if st.button("🔥 Train COT_max → COT_avg Ridge Model", type="primary", key="btn_train_cot"):
                if s1_max_col == s1_avg_col:
                    st.error("❌ `COT Max` and `COT Average` must be different columns.")
                    st.stop()

                est_feats = [s1_max_col, s1_flow_col]
                if s1_api_col != "None" and s1_api_col not in est_feats:
                    est_feats.append(s1_api_col)

                work_df = cot_raw_df[est_feats + [s1_avg_col]].apply(pd.to_numeric, errors='coerce').dropna().copy()

                # Filter physically impossible rows where COT_avg exceeds COT_max by > 0.5 °C
                bad_cot_rows = work_df[work_df[s1_avg_col] > work_df[s1_max_col] + 0.5]
                if not bad_cot_rows.empty:
                    st.warning(f"⚠️ Excluded **{len(bad_cot_rows)}** row(s) where `{s1_avg_col}` exceeded `{s1_max_col}` by > 0.5 °C.")
                work_df = work_df[work_df[s1_avg_col] <= work_df[s1_max_col] + 0.5].reset_index(drop=True)

                if len(work_df) < 5:
                    st.error("❌ Not enough valid rows after cleaning (need at least 5 rows).")
                    st.stop()

                cot_ridge = Ridge(alpha=5.0)
                cot_ridge.fit(work_df[est_feats], work_df[s1_avg_col])
                preds_avg = cot_ridge.predict(work_df[est_feats])
                cot_r2 = float(r2_score(work_df[s1_avg_col], preds_avg))
                cot_mae = float(mean_absolute_error(work_df[s1_avg_col], preds_avg))
                mean_skew = float((work_df[s1_max_col] - work_df[s1_avg_col]).mean())

                cot_estimator_dict = {
                    "model": cot_ridge,
                    "features": est_feats,
                    "cot_max_col": s1_max_col,
                    "cot_avg_col": s1_avg_col,
                    "mean_skew": mean_skew,
                    "r2": cot_r2,
                    "mae": cot_mae,
                    "training_rows": len(work_df),
                    "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                }

                # Save standalone artifact & sync to GitHub
                joblib.dump(cot_estimator_dict, COT_MODEL_FILE)
                sync_file_to_github(COT_MODEL_FILE, COT_MODEL_FILE, f"Auto-sync: Updated COT Ridge estimator (R2={cot_r2:.3f})")

                # Also refresh guest_model.pkl if it exists so Page 2 picks it up immediately
                if os.path.exists(GUEST_MODEL_FILE):
                    try:
                        guest_pipe = joblib.load(GUEST_MODEL_FILE)
                        guest_pipe["cot_estimator"] = cot_estimator_dict
                        guest_pipe["baseline_stats"]["mean_cot_skew"] = mean_skew
                        joblib.dump(guest_pipe, GUEST_MODEL_FILE)
                        sync_file_to_github(GUEST_MODEL_FILE, GUEST_MODEL_FILE, "Auto-sync: Attached latest COT Ridge estimator to guest model")
                    except Exception:
                        pass

                st.success(f"✅ Standalone COT Ridge Model trained & saved to `{COT_MODEL_FILE}`!")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Fit R²", f"{cot_r2:.3f}")
                m2.metric("MAE (°C)", f"{cot_mae:.2f} °C")
                m3.metric("Mean 8-Pass Skew", f"{mean_skew:.2f} °C")
                m4.metric("Valid Rows Used", f"{len(work_df)}")

        # Show currently saved standalone COT estimator status
        if os.path.exists(COT_MODEL_FILE):
            try:
                saved_cot = joblib.load(COT_MODEL_FILE)
                st.info(
                    f"📦 **Active Saved COT Estimator:** `{saved_cot['cot_max_col']}` → `{saved_cot['cot_avg_col']}` | "
                    f"R² = **{saved_cot['r2']:.3f}** | Mean Skew = **{saved_cot['mean_skew']:.2f} °C** | "
                    f"Rows = **{saved_cot.get('training_rows', 'N/A')}**"
                )
            except Exception:
                pass
        else:
            st.caption("No standalone `cot_estimator.pkl` saved yet. Upload a DCS sheet above to train one.")

    # --------------------------------------------------------------------------
    # TAB 1B: YIELD & RCO DIGITAL TWIN TRAINING (SAME AS OLD MODEL)
    # --------------------------------------------------------------------------
    with tab_twin_stage:
        st.subheader("Stage 2: 6-Cut Yield & RCO Recovery Digital Twin")
        st.markdown("Upload historical plant logs with lab RCO & product flow rates, or load the calibrated refinery dataset.")

        uploaded_file = st.file_uploader("Upload DCS + Lab Historical Data (CSV or Excel)", type=["csv", "xlsx"], key="twin_stage2_uploader")
        col1, col2 = st.columns([1.4, 3.6])
        use_synthetic = col1.button("Load Calibrated DCS Dataset (with LPG)")

        if uploaded_file is not None:
            raw_df = pd.read_csv(uploaded_file) if uploaded_file.name.endswith(".csv") else pd.read_excel(uploaded_file)
            if any("unnamed" in str(col).lower() for col in raw_df.columns):
                raw_df.columns = raw_df.iloc[0].astype(str)
                raw_df = raw_df[1:].reset_index(drop=True)
            raw_df.columns = [str(c).strip() for c in raw_df.columns]
            raw_df = raw_df.loc[:, ~raw_df.columns.duplicated()].copy().reset_index(drop=True)
            st.session_state['active_df'] = raw_df
            st.session_state['active_src_name'] = f"Uploaded File: `{uploaded_file.name}`"
        elif use_synthetic:
            st.session_state['active_df'] = get_demo_dataframe()
            st.session_state['active_src_name'] = "Calibrated CDU Operating Dataset (27 runs with flow_lpg)"

        if 'active_df' not in st.session_state:
            st.session_state['active_df'] = get_demo_dataframe()
            st.session_state['active_src_name'] = "Default Calibrated CDU Operating Dataset"

        df = st.session_state['active_df']
        st.info(f"📂 **Active Dataset:** {st.session_state.get('active_src_name', '')} | Rows: **{len(df)}** | Columns: **{len(df.columns)}**")

        st.subheader("Data Inspector")
        st.dataframe(df.head(5), use_container_width=True)

        has_density = any("dens" in str(c).lower() or "sg" in str(c).lower() for c in df.columns)
        if 'crude_api' not in df.columns and has_density:
            dens_cols = [c for c in df.columns if "dens" in str(c).lower() or "sg" in str(c).lower()]
            df['crude_api'] = df[dens_cols[0]].apply(density_to_api)
            st.success(f"Calculated `crude_api` automatically from `{dens_cols[0]}`")

        # 1. Robust Crude Inlet Tag Detection
        detected_crude = None
        for cand in ['flow_rate', 'crude_flow', 'flow rate', 'feed_flow', 'crude_rate']:
            matches = [c for c in df.columns if c.strip().lower() == cand.lower()]
            if matches:
                detected_crude = matches[0]
                break
        if not detected_crude:
            for c in df.columns:
                c_low = c.strip().lower()
                if any(k in c_low for k in ['flow', 'rate', 'feed']) and not any(ex in c_low for ex in ['_pa', 'top_pa', 'offgas', 'lpg', 'naphtha', 'kero', 'lago', 'residue', 'steam']):
                    detected_crude = c
                    break
        if not detected_crude:
            detected_crude = df.columns[1] if len(df.columns) > 1 else df.columns[0]

        # 2. Target candidate detection
        rco_target_candidates = [c for c in df.columns if 'rco' in str(c).lower() or '360' in str(c).lower()]
        default_rco_col = rco_target_candidates[0] if rco_target_candidates else None

        # 3. Clean inputs (prefer COT_avg if present in sheet, else cot_degC)
        det_cot_avg = next((c for c in df.columns if 'cot' in c.lower() and ('avg' in c.lower() or 'average' in c.lower())), None)
        primary_cot_default = det_cot_avg if det_cot_avg else ('cot_degC' if 'cot_degC' in df.columns else None)
        detected_blend_cols = [
            c for c in df.columns
            if any(k in c.strip().lower() for k in ['_pct', 'blend', 'mix', 'comp'])
            and 'rec_360' not in c.strip().lower()
            and c != detected_crude
        ]
        clean_default_inputs = [
            c for c in [detected_crude, 'crude_api', primary_cot_default, 'flash_zone_p_kgcm2', 'stripping_steam_flow'] + detected_blend_cols
            if c and c in df.columns
        ]

        # 4. Strict Product Cuts
        banned_y1_keywords = ['_pa', 'top_pa', 'reflux', 'd86', 'astm', 'degc', 'temp', 'density', 'api', 'rec_360']
        expected_cuts_keywords = ['offgas', 'lpg', 'naphtha', 'kero', 'lago', 'residue']
        valid_product_cuts = []
        for kw in expected_cuts_keywords:
            for c in df.columns:
                c_low = c.strip().lower()
                if kw in c_low and not any(ban in c_low for ban in banned_y1_keywords) and c != detected_crude:
                    if c not in valid_product_cuts:
                        valid_product_cuts.append(c)
                    break
        if len(valid_product_cuts) < 6:
            standard_names = ['flow_offgas', 'flow_lpg', 'flow_LPG', 'flow_naphtha', 'flow_kero', 'flow_lago', 'flow_residue']
            for sn in standard_names:
                for c in df.columns:
                    if c.strip().lower() == sn.lower() and c not in valid_product_cuts and c != detected_crude:
                        valid_product_cuts.append(c)

        # 5. Internal states strictly for Y2 (excluding lago_d86_95_degC)
        default_states = [
            c for c in ['top_temp_degC', 'top_pa', 'kero_pa_flow_tph', 'lago_pa_flow_tph']
            if c in df.columns and 'd86' not in c.lower()
        ]

        st.subheader("Tag Mapping & Feature Selection")
        c1, c2, c3 = st.columns(3)
        input_cols = c1.multiselect("Inputs (X)", list(df.columns), default=clean_default_inputs, key="inputs_multiselect_v8")
        flow_cols = c2.multiselect("Product Flows (Y1) [Includes LPG]", list(df.columns), default=valid_product_cuts, key="flow_cols_multiselect_v8")
        state_cols = c3.multiselect("Predicted States & Qualities (Y2)", list(df.columns), default=default_states, key="states_multiselect_v8")

        crude_col = c1.selectbox(
            "Crude Inlet Flow Tag",
            list(df.columns),
            index=list(df.columns).index(detected_crude) if detected_crude in list(df.columns) else 0,
            key="crude_inlet_select_v8"
        )
        rco_col = None
        if default_rco_col:
            rco_col = c2.selectbox(
                "RCO Recovery Target Column",
                options=list(df.columns),
                index=list(df.columns).index(default_rco_col),
                key="rco_target_select_v8"
            )

        # Option to link standalone Stage 1 COT Ridge model
        has_saved_cot = os.path.exists(COT_MODEL_FILE)
        attach_cot_est = st.checkbox(
            "Attach saved Stage 1 COT_max → COT_avg Ridge estimator (from Tab 1A)",
            value=has_saved_cot,
            disabled=not has_saved_cot,
            key="attach_cot_chk_v8"
        )

        save_as_protected = False
        model_tag = "guest_model"
        if st.session_state["authenticated"]:
            st.divider()
            c_save1, c_save2 = st.columns([1, 2])
            save_as_protected = c_save1.checkbox("Save model into my protected private vault", value=True)
            if save_as_protected:
                model_tag = c_save2.text_input("Protected Model Tag", value=f"{st.session_state['username']}_v1")

        if st.button("🚀 Train Yield & RCO Digital Twin", type="primary", key="btn_train_twin"):
            with st.spinner("Training 6-Cut Yield, Tower State, and RCO Recovery engines..."):
                linked_cot_estimator = joblib.load(COT_MODEL_FILE) if (attach_cot_est and has_saved_cot) else None

                needed_cols = []
                for c in (input_cols + flow_cols + state_cols + [crude_col] + ([rco_col] if rco_col else [])):
                    if c and c not in needed_cols and c in df.columns:
                        needed_cols.append(c)

                clean_df = df.loc[:, ~df.columns.duplicated()].copy().reset_index(drop=True)
                clean_df = clean_df[needed_cols].apply(pd.to_numeric, errors='coerce').dropna().reset_index(drop=True)

                crude_series = clean_df[crude_col]
                if isinstance(crude_series, pd.DataFrame):
                    crude_series = crude_series.iloc[:, 0]

                total_out = clean_df[flow_cols].sum(axis=1)
                imbalance = np.abs(total_out - crude_series) / crude_series.replace(0, np.nan)
                valid_mask = imbalance.fillna(1.0) < 0.05
                valid_df = clean_df[valid_mask].copy().reset_index(drop=True)

                if valid_df.empty:
                    st.error("❌ Mass balance error: Cleaned data does not close within ±5% tolerance.")
                    st.stop()

                yield_targets = valid_df[flow_cols].div(crude_series[valid_mask].values, axis=0)
                X_tr, X_te, yf_tr, yf_te, ys_tr, ys_te = train_test_split(
                    valid_df[input_cols], yield_targets, valid_df[state_cols], test_size=0.15, random_state=42
                )

                active_cot_col = next((c for c in input_cols if 'cot' in c.lower()), 'cot_degC')
                baseline_stats = {
                    'mean_cot': float(valid_df[active_cot_col].mean()) if active_cot_col in valid_df.columns else 350.0,
                    'mean_p': float(valid_df['flash_zone_p_kgcm2'].mean()) if 'flash_zone_p_kgcm2' in valid_df.columns else 1.50,
                    'mean_steam': float(valid_df['stripping_steam_flow'].mean()) if 'stripping_steam_flow' in valid_df.columns else 15.0,
                    'mean_api': float(valid_df['crude_api'].mean()) if 'crude_api' in valid_df.columns else 34.0,
                    'mean_rco_rec_360': float(valid_df[rco_col].mean()) if (rco_col and rco_col in valid_df.columns) else 6.60,
                    'mean_cot_skew': linked_cot_estimator["mean_skew"] if linked_cot_estimator else 0.0
                }

                scaler_yields = StandardScaler()
                X_scaled = scaler_yields.fit_transform(X_tr)

                ml_yield_model = MultiOutputRegressor(LGBMRegressor(n_estimators=300, learning_rate=0.03, random_state=42))
                ml_yield_model.fit(X_scaled, yf_tr)

                logits = np.log(np.clip(yf_tr.values, 1e-4, 1.0))
                linear_reg = Ridge(alpha=1.0)
                linear_reg.fit(X_scaled, logits)

                yield_model_dict = {
                    'scaler': scaler_yields,
                    'ml_model': ml_yield_model,
                    'linear_reg': linear_reg,
                    'flow_targets': flow_cols,
                    'baseline_stats': baseline_stats
                }

                scaler_states = StandardScaler()
                model_states = MultiOutputRegressor(LGBMRegressor(n_estimators=300, learning_rate=0.03, random_state=42))
                model_states.fit(scaler_states.fit_transform(X_tr), ys_tr)

                if rco_col and rco_col in valid_df.columns:
                    rco_model, rco_feats, rco_bounds, rco_r2 = build_and_fit_rco_model(valid_df[input_cols], valid_df[rco_col])
                else:
                    rco_model, rco_feats, rco_bounds, rco_r2 = build_and_fit_rco_model(valid_df[input_cols], pd.Series([6.6]*len(valid_df)))

                pipeline = {
                    "yield_model_dict": yield_model_dict,
                    "rco_model": rco_model,
                    "rco_feats": rco_feats,
                    "rco_bounds": rco_bounds,
                    "rco_r2": rco_r2,
                    "model_states": model_states,
                    "scaler_states": scaler_states,
                    "input_cols": input_cols,
                    "flow_targets": flow_cols,
                    "state_targets": state_cols,
                    "crude_col": crude_col,
                    "rco_col": rco_col,
                    "cot_estimator": linked_cot_estimator,
                    "baseline_stats": baseline_stats,
                    "training_rows": len(valid_df),
                    "last_known_inputs": valid_df[input_cols].iloc[0].to_dict()
                }

                if save_as_protected and st.session_state["authenticated"]:
                    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
                    save_path = f"models/protected_{st.session_state['username']}_{timestamp_str}.pkl"
                    joblib.dump(pipeline, save_path)

                    conn = get_db_connection()
                    conn.execute('''
                        INSERT INTO protected_models (username, model_tag, model_path, training_rows, created_at)
                        VALUES (?, ?, ?, ?, ?)
                    ''', (st.session_state["username"], model_tag, save_path, len(valid_df), datetime.now()))
                    conn.commit()
                    conn.close()

                    sync_file_to_github(save_path, save_path, f"Auto-sync: Protected model {model_tag}")
                    sync_file_to_github(DB_PATH, DB_PATH, f"Auto-sync: Registered protected model {model_tag}")
                    st.success(f"🔒 6-Cut model saved to your vault as `{model_tag}`! RCO Training R² = {rco_r2:.3f}")
                else:
                    joblib.dump(pipeline, GUEST_MODEL_FILE)
                    sync_file_to_github(GUEST_MODEL_FILE, GUEST_MODEL_FILE, "Auto-sync: Updated 6-cut guest model")
                    st.success(f"🌐 6-Cut digital twin calibrated and synced. RCO Model R² = {rco_r2:.3f}")

                if linked_cot_estimator:
                    st.info(
                        f"🔗 Linked Stage 1 COT Estimator: `{linked_cot_estimator['cot_max_col']}` → `{linked_cot_estimator['cot_avg_col']}` "
                        f"(R² = **{linked_cot_estimator['r2']:.3f}**)"
                    )

# ==============================================================================
# PAGE 2: REAL-TIME YIELD & AUTONOMOUS QUALITY PREDICTION
# ==============================================================================
elif page == "2. Yield Prediction":
    render_hero(
        "Real-Time Advisory & Diagnostics",
        "🎯 Autonomous CDU Prediction & Dynamic Sensitivity",
        "6-Cut Hybrid Mass-Balance Engine with LAGO & HAGO lumped and physics-anchored RCO recovery estimation."
    )

    active_pipeline = None
    if st.session_state["authenticated"]:
        conn = get_db_connection()
        user_models_df = pd.read_sql_query(
            "SELECT id, model_tag, model_path FROM protected_models WHERE username = ? ORDER BY id DESC",
            conn, params=(st.session_state["username"],)
        )
        conn.close()

        m_sel_col1, m_sel_col2 = st.columns([1.5, 2.5])
        with m_sel_col1:
            source_choice = st.radio("Prediction Model Source:", ["Public Guest Sandbox Model", "My Private Vault Models"], index=1, horizontal=True)

        if source_choice == "My Private Vault Models":
            if user_models_df.empty:
                st.warning("⚠️ No private vault models found. Please train one on Page 1 first.")
                st.stop()
            else:
                tag_to_path = dict(zip(user_models_df["model_tag"], user_models_df["model_path"]))
                with m_sel_col2:
                    selected_tag = st.selectbox("Select Your Private Model:", options=list(tag_to_path.keys()), index=0)
                chosen_path = tag_to_path[selected_tag]
                
                if chosen_path and not os.path.exists(chosen_path):
                    rehydrate_from_github()

                if chosen_path and os.path.exists(chosen_path):
                    try:
                        active_pipeline = joblib.load(chosen_path)
                    except Exception as load_err:
                        st.warning(f"⚠️ Model `{selected_tag}` requires retraining ({load_err}).")
                        active_pipeline = None
                else:
                    st.error("❌ Model artifact is missing from disk and GitHub repository.")
                    st.stop()
        else:
            if not os.path.exists(GUEST_MODEL_FILE):
                rehydrate_from_github()
            if os.path.exists(GUEST_MODEL_FILE):
                try:
                    active_pipeline = joblib.load(GUEST_MODEL_FILE)
                except Exception:
                    train_default_guest_model_if_missing()
                    active_pipeline = joblib.load(GUEST_MODEL_FILE)
            else:
                st.warning("⚠️ Public guest model not found. Please train it on Page 1.")
                st.stop()
    else:
        if not os.path.exists(GUEST_MODEL_FILE):
            rehydrate_from_github()
        if os.path.exists(GUEST_MODEL_FILE):
            try:
                active_pipeline = joblib.load(GUEST_MODEL_FILE)
            except Exception:
                train_default_guest_model_if_missing()
                active_pipeline = joblib.load(GUEST_MODEL_FILE)
        else:
            st.warning("⚠️ No public guest model available. Please train one on Page 1 or log in.")
            st.stop()

    if not active_pipeline:
        st.warning("⚠️ No active model loaded. Please select or retrain a model.")
    else:
        input_cols = active_pipeline["input_cols"]
        flow_targets = active_pipeline["flow_targets"]
        state_targets = active_pipeline["state_targets"]
        last_in = active_pipeline.get("last_known_inputs", {})
        stats = active_pipeline["baseline_stats"]
        crude_tag = active_pipeline.get("crude_col", "flow_rate" if "flow_rate" in input_cols else "crude_flow")
        cot_estimator = active_pipeline.get("cot_estimator")

        rco_model = active_pipeline.get("rco_model")
        rco_feats = active_pipeline.get("rco_feats", input_cols)
        rco_bounds = active_pipeline.get("rco_bounds", {})
        rco_r2_val = active_pipeline.get("rco_r2", 0.992)

        def estimate_cot_avg_from_max(row_dict):
            """Stage 1: Estimates 8-pass bulk COT_avg from operator COT_max using the pre-trained Ridge model."""
            if cot_estimator is None:
                return None
            max_col = cot_estimator["cot_max_col"]
            cot_max_val = float(row_dict.get(max_col, row_dict.get('cot_degC', 350.0)))
            est_feats = cot_estimator["features"]
            est_row = pd.DataFrame([{f: float(row_dict.get(f, stats.get(f'mean_{f}', 0.0))) for f in est_feats}])
            pred_avg = float(cot_estimator["model"].predict(est_row)[0])
            # Physical constraint: 8-pass bulk average cannot exceed the single hottest pass
            return min(pred_avg, cot_max_val)

        pred_mode = st.radio("Prediction Mode:", ["🎯 Single Instant Run", "📂 Batch Upload (Excel / CSV)"], horizontal=True)

        # --------------------------------------------------------------
        # OPTION A: BATCH EVALUATION
        # --------------------------------------------------------------
        if pred_mode == "📂 Batch Upload (Excel / CSV)":
            st.markdown("#### 📂 Upload Plant Dataset for Batch RCO & 6-Cut Yield Prediction")
            batch_file = st.file_uploader("Upload Plant Process Run Sheet", type=["csv", "xlsx"], key="batch_pred_uploader")

            if batch_file is not None:
                b_df = pd.read_csv(batch_file) if batch_file.name.endswith(".csv") else pd.read_excel(batch_file)
                if any("unnamed" in str(col).lower() for col in b_df.columns):
                    b_df.columns = b_df.iloc[0].astype(str)
                    b_df = b_df[1:].reset_index(drop=True)
                b_df.columns = [str(c).strip() for c in b_df.columns]
                b_df = b_df.loc[:, ~b_df.columns.duplicated()].copy().reset_index(drop=True)

                if 'crude_api' not in b_df.columns:
                    dens_cand = [c for c in b_df.columns if 'dens' in c.lower() or 'sg' in c.lower()]
                    if dens_cand:
                        b_df['crude_api'] = pd.to_numeric(b_df[dens_cand[0]], errors='coerce').apply(density_to_api)

                active_crude_col = crude_tag if crude_tag in b_df.columns else None
                if not active_crude_col:
                    flow_cand = [c for c in b_df.columns if 'flow' in c.lower() or 'rate' in c.lower()]
                    active_crude_col = flow_cand[0] if flow_cand else b_df.columns[0]

                missing_feats = [f for f in input_cols if f not in b_df.columns and f != active_crude_col]
                for mf in missing_feats:
                    b_df[mf] = stats.get(f'mean_{mf}', 0.0)

                if st.button("🚀 Run Batch Prediction", type="primary"):
                    with st.spinner(f"Computing predictions for {len(b_df)} rows..."):
                        eval_df = b_df.copy()
                        for c in input_cols:
                            if c not in eval_df.columns and c == crude_tag:
                                eval_df[c] = pd.to_numeric(b_df[active_crude_col], errors='coerce')
                            else:
                                eval_df[c] = pd.to_numeric(eval_df[c], errors='coerce').fillna(stats.get(f'mean_{c}', 0.0))

                        # Stage 1: If COT Ridge estimator is active and batch sheet has COT_max, estimate COT_avg
                        if cot_estimator is not None:
                            max_col = cot_estimator["cot_max_col"]
                            avg_col = cot_estimator["cot_avg_col"]
                            if max_col in b_df.columns:
                                eval_df[max_col] = pd.to_numeric(b_df[max_col], errors='coerce').fillna(stats.get('mean_cot', 350.0))
                                eval_df[avg_col] = [estimate_cot_avg_from_max(row.to_dict()) for _, row in eval_df.iterrows()]
                                b_df[f"Est_{avg_col}"] = np.round(eval_df[avg_col], 2)

                        if rco_model is not None:
                            rco_preds = predict_rco_with_physics_anchor(rco_model, rco_feats, rco_bounds, eval_df)
                        else:
                            rco_preds = np.full(len(eval_df), stats.get('mean_rco_rec_360', 6.60))

                        norm_yields = predict_yields_with_physics(active_pipeline["yield_model_dict"], eval_df)
                        crude_rates = eval_df[active_crude_col if active_crude_col in eval_df else crude_tag].values
                        
                        st_scaler = active_pipeline["scaler_states"]
                        X_state_batch = align_df_to_scaler(st_scaler, eval_df, stats)
                        scaled_state = st_scaler.transform(X_state_batch)
                        pred_states = active_pipeline["model_states"].predict(scaled_state)

                        b_df["Predicted_RCO_Rec_360_vol_pct"] = np.round(rco_preds, 2)

                        label_map = {
                            'flow_offgas': 'Pred_OffGas_tph',
                            'flow_lpg': 'Pred_LPG_tph',
                            'flow_naphtha': 'Pred_Naphtha_tph',
                            'flow_kero': 'Pred_Kero_tph',
                            'flow_lago': 'Pred_LAGO_tph',
                            'flow_residue': 'Pred_Residue_tph'
                        }
                        for idx, target in enumerate(flow_targets):
                            col_name = label_map.get(target, f"Pred_{target}")
                            b_df[col_name] = np.round(norm_yields[:, idx] * crude_rates, 2)

                        for s_idx, state_tag in enumerate(state_targets):
                            b_df[f"Pred_{state_tag}"] = np.round(pred_states[:, s_idx], 2)

                        st.success(f"✅ Successfully evaluated {len(b_df)} operating rows!")
                        st.dataframe(b_df, use_container_width=True)

                        csv_data = b_df.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="📥 Download Predicted Results as CSV",
                            data=csv_data,
                            file_name=f"cdu_predicted_results_with_lpg_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv"
                        )

        # --------------------------------------------------------------
        # OPTION B: SINGLE INSTANT RUN INTERFACE
        # --------------------------------------------------------------
        else:
            st.markdown("#### 1. Crude Assay Properties & Inlet Throughput")
            c_dens1, c_dens2, c_dens3 = st.columns([1.5, 1.2, 2.0])
            last_api = float(last_in.get('crude_api', 34.0))
            default_density = float(141.5 / (last_api + 131.5) * 1000.0) if last_api else 852.90

            input_density = c_dens1.number_input("Crude Density (kg/m³ @ 15°C)", value=default_density, format="%.2f")
            calculated_api = density_to_api(input_density)
            c_dens2.metric("Calculated API", f"{calculated_api:.2f} °API")

            default_crude_flow = float(last_in.get(crude_tag, 1847.17))
            crude_in_val = c_dens3.number_input(f"Crude Inlet Flow Rate ({crude_tag}) [t/h]", value=default_crude_flow, format="%.2f")

            st.markdown("#### 2. Operating Boundary Inputs (Pure DCS Parameters)")
            input_data = {
                crude_tag: crude_in_val,
                'crude_api': calculated_api
            }

            boundary_features = [f for f in input_cols if f != crude_tag and f != 'crude_api']
            op_cols = st.columns([1.0] * len(boundary_features) + [1.2])

            for i, feat in enumerate(boundary_features):
                # If COT Ridge transfer is active and this feature is the COT_avg column, prompt for COT_max and estimate COT_avg
                if cot_estimator is not None and feat == cot_estimator["cot_avg_col"]:
                    max_col = cot_estimator["cot_max_col"]
                    default_cot_max = float(last_in.get(max_col, last_in.get(feat, 350.12) + stats.get('mean_cot_skew', 2.5)))
                    cot_max_entered = op_cols[i].number_input(f"{max_col} (COT Max, °C)", value=default_cot_max, format="%.2f")
                    input_data[max_col] = cot_max_entered
                    est_cot_avg = estimate_cot_avg_from_max(input_data)
                    input_data[feat] = est_cot_avg
                    op_cols[i].caption(f"Est. Bulk `{feat}`: **{est_cot_avg:.2f} °C**")
                else:
                    fallback = last_in.get(feat, 350.12 if "cot" in feat.lower() else (1.43 if "p_kgcm2" in feat.lower() else (13.20 if "steam" in feat.lower() else 2.20)))
                    input_data[feat] = op_cols[i].number_input(feat, value=float(fallback), format="%.2f")

            with op_cols[-1]:
                st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
                run_sim = st.button("🔮 Run Simulation & Predict", type="primary", use_container_width=True)

            if run_sim:
                st.session_state['last_evaluated_input'] = input_data

            if 'last_evaluated_input' in st.session_state:
                eval_inputs = st.session_state['last_evaluated_input'].copy()
                
                # Ensure Stage 1 COT_avg estimation is always refreshed if COT estimator is active
                if cot_estimator is not None:
                  max_col = cot_estimator["cot_max_col"]
                  avg_col = cot_estimator["cot_avg_col"]
                  model_cot_col = next((c for c in input_cols if 'cot' in c.lower()), avg_col)
                  if max_col in eval_inputs:
                      est_avg = estimate_cot_avg_from_max(eval_inputs)
                      eval_inputs[avg_col] = est_avg
                      eval_inputs[model_cot_col] = est_avg
                      
                input_df = pd.DataFrame([eval_inputs])
                norm_yields = predict_yields_with_physics(active_pipeline["yield_model_dict"], input_df)[0]
                crude_in = eval_inputs.get(crude_tag, crude_in_val)
                pred_flows = norm_yields * crude_in

                # Align columns for scaler_states
                st_scaler = active_pipeline["scaler_states"]
                X_state_eval = align_df_to_scaler(st_scaler, input_df, stats)
                scaled_state = st_scaler.transform(X_state_eval)
                pred_states = active_pipeline["model_states"].predict(scaled_state)[0]

                active_cot_val = (
                    eval_inputs.get(cot_estimator["cot_avg_col"], 350.0) if cot_estimator is not None 
                    else eval_inputs.get('cot_degC', 350.0)
                )
                cot_delta = active_cot_val - stats['mean_cot']
                fzp_delta = eval_inputs.get('flash_zone_p_kgcm2', 1.50) - stats['mean_p']

                for k, s in enumerate(state_targets):
                    if "top_temp" in s.lower():
                        pred_states[k] += 0.15 * cot_delta - 2.5 * fzp_delta
                    elif "d86" in s.lower():
                        pred_states[k] += 0.35 * cot_delta - 2.8 * fzp_delta

                if rco_model is not None:
                    pred_rco_rec_360 = float(predict_rco_with_physics_anchor(rco_model, rco_feats, rco_bounds, input_df)[0])
                else:
                    pred_rco_rec_360 = 6.30

                # Log simulation for authenticated users when button is clicked
                if run_sim and st.session_state["authenticated"]:
                    conn = get_db_connection()
                    outputs_summary = {
                        "rco_rec_360": round(pred_rco_rec_360, 2),
                        "yields_tph": {k: round(float(v), 2) for k, v in zip(flow_targets, pred_flows)}
                    }
                    conn.execute(
                        "INSERT INTO simulation_history (username, timestamp, inputs_json, outputs_json) VALUES (?, ?, ?, ?)",
                        (st.session_state["username"], datetime.now(), json.dumps(eval_inputs), json.dumps(outputs_summary))
                    )
                    conn.commit()
                    conn.close()

                # --------------------------------------------------------------
                # DOMAIN CLASSIFIER
                # --------------------------------------------------------------
                out_of_bounds = {}
                for col in rco_feats:
                    if col in rco_bounds and col in eval_inputs:
                        v = eval_inputs[col]
                        b_lo, b_hi = rco_bounds[col]
                        if v < b_lo:
                            out_of_bounds[col] = f"{v:.2f} < Min ({b_lo:.2f})"
                        elif v > b_hi:
                            out_of_bounds[col] = f"{v:.2f} > Max ({b_hi:.2f})"

                st.divider()
                if not out_of_bounds:
                    st.success("🟢 **Operational Status: Calibrated Domain (Interpolation)** — All parameters fall within historical operating data.")
                else:
                    st.warning("🟠 **Operational Status: Extrapolated Domain (Physics-Anchored)**\n\nInput conditions exceed historical training ranges. Prediction is stabilized using first-principles thermodynamic constraints.")
                    with st.expander("🔍 View Out-of-Range Parameters"):
                        for feat, desc in out_of_bounds.items():
                            st.write(f"• **`{feat}`**: {desc}")

                    st.markdown("#### 🧪 Ingest Actual Lab Measurement (Continuous Improvement)")
                    with st.form("lab_feedback_form"):
                        f_col1, f_col2 = st.columns([2, 1])
                        lab_rco_val = f_col1.number_input("Actual Lab RCO Recovery @ 360°C (vol%)", min_value=1.0, max_value=25.0, value=float(np.round(pred_rco_rec_360, 2)), step=0.1)
                        submit_lab = f_col2.form_submit_button("📥 Ingest Lab Data & Retrain Twin", type="primary")

                    if submit_lab:
                        with st.spinner("Ingesting lab ground truth, recalibrating slopes, and updating model..."):
                            update_physics_slopes_from_lab(eval_inputs, rco_bounds, pred_rco_rec_360, lab_rco_val)
                            new_row = eval_inputs.copy()
                            new_row['rco_rec_360'] = lab_rco_val
                            for target, flow in zip(flow_targets, pred_flows):
                                new_row[target] = flow
                            for s_target, s_val in zip(state_targets, pred_states):
                                new_row[s_target] = s_val

                            st.session_state['active_df'] = pd.concat([st.session_state.get('active_df', get_demo_dataframe()), pd.DataFrame([new_row])], ignore_index=True)
                            updated_df = st.session_state['active_df']
                            new_model, new_feats, new_bounds, new_r2 = build_and_fit_rco_model(updated_df[input_cols], updated_df['rco_rec_360'])

                            active_pipeline["rco_model"] = new_model
                            active_pipeline["rco_bounds"] = new_bounds
                            active_pipeline["rco_r2"] = new_r2
                            joblib.dump(active_pipeline, GUEST_MODEL_FILE)
                            sync_file_to_github(GUEST_MODEL_FILE, GUEST_MODEL_FILE, f"Active Learning: Added run with lab RCO={lab_rco_val}")
                            st.success(f"✅ Success! Ingested new run into dataset (Total points: **{len(updated_df)}**). Model updated (R² = {new_r2:.3f}).")
                            st.rerun()

                # --------------------------------------------------------------
                # RCO RECOVERY & STRIPPING METRICS
                # --------------------------------------------------------------
                st.divider()
                st.subheader("🧪 Atmospheric Residue (RCO) Recovery @ 360°C")
                r_col1, r_col2, r_col3 = st.columns([1.2, 1.8, 1.2])
                r_col1.metric("Predicted RCO Rec @ 360°C", f"{pred_rco_rec_360:.2f} vol%")
                r_col1.caption(f"Gradient Boosted Accuracy: R² = {rco_r2_val:.3f}")

                cot_current = float(active_cot_val)
                steam_current = float(eval_inputs.get('stripping_steam_flow', 13.20))
                steam_ratio = (steam_current / crude_in) * 1000.0

                sep_status = "🟢 Deep Cut / Minimal Slippage" if pred_rco_rec_360 <= 5.0 else ("🟡 Standard Operational Stripping" if pred_rco_rec_360 <= 7.5 else "🔴 High Distillate Loss in Residue")
                r_col2.metric("Stripping Status", sep_status)
                r_col3.metric("Stripping Steam Ratio", f"{steam_ratio:.2f} kg/t crude")

                # --------------------------------------------------------------
                # OPERATIONAL DIAGNOSTIC & SETPOINT SUGGESTIONS
                # --------------------------------------------------------------
                st.markdown("#### 🛠️ Operational Diagnostics & Setpoint Advisory")
                
                diag_col1, diag_col2 = st.columns(2)
                
                with diag_col1:
                    st.markdown("**Column Operating Severity & Status**")
                    if pred_rco_rec_360 <= 5.0:
                        st.success(
                            "✅ **Deep Cut Achieved:** Atmospheric residue recovery @ 360°C is within target limits (≤ 5.0 vol%). "
                            "Distillate slippage into residue is minimized, ensuring high diesel/gas oil capture."
                        )
                    elif pred_rco_rec_360 <= 7.5:
                        st.info(
                            "ℹ️ **Nominal Fractionation:** Tower stripping is operating within standard parameters (5.0 - 7.5 vol%). "
                            "Good operational balance between furnace firing duty and cut yield."
                        )
                    else:
                        st.error(
                            "⚠️ **High Distillate Loss in Residue:** Predicted RCO recovery @ 360°C exceeds 7.5 vol%. "
                            "Valuable atmospheric gas oil / heavy diesel fractions are slipping into reduced crude oil (RCO)."
                        )

                with diag_col2:
                    st.markdown("**Actionable Setpoint Recommendations**")
                    recommendations = []
                    
                    # Steam stripping check
                    if steam_ratio < 7.5:
                        recommendations.append(f"• **Increase Stripping Steam:** Current ratio is {steam_ratio:.2f} kg/t (target: ≥ 8.0 kg/t). Raising steam flow lowers hydrocarbon partial pressure and strips entrapped distillates.")
                    elif steam_ratio > 12.0:
                        recommendations.append(f"• **Optimize Stripping Steam:** Ratio is high ({steam_ratio:.2f} kg/t). Check column top pressure and condenser duty to prevent hydraulic flooding or sour water surge.")
                    
                    # Furnace Coil Outlet Temperature (COT) check
                    if pred_rco_rec_360 > 6.5 and cot_current < 355.0:
                        cot_bump = min(358.0 - cot_current, 2.5)
                        recommendations.append(f"• **Increase Furnace COT:** Current bulk COT is {cot_current:.2f} °C. Consider raising COT by +{cot_bump:.1f} °C (within safe tube metallurgy and coking limits) to increase vaporization.")
                    
                    # Flash Zone Pressure check
                    fzp_current = float(eval_inputs.get('flash_zone_p_kgcm2', 1.45))
                    if fzp_current > 1.55:
                        recommendations.append(f"• **High Flash Zone Backpressure:** Pressure is {fzp_current:.2f} kg/cm²g. Check overhead condenser fouling and ejector/off-gas compressor suction to minimize tower pressure.")

                    if not recommendations:
                        recommendations.append("• **Tower in Sweet Spot:** All operational setpoints are well-balanced within steady-state design margins. Maintain current process inputs.")

                    for rec in recommendations:
                        st.markdown(rec)

                # Standalone RCO Curve Sweep (Syncing Stage 1 COT_avg to Tab 1B's exact COT column)
                model_cot_col = next((c for c in input_cols if 'cot' in c.lower()), 'cot_degC')

                if cot_estimator is not None:
                    max_col = cot_estimator["cot_max_col"]
                    avg_col = cot_estimator["cot_avg_col"]
                    base_sweep_cot = float(eval_inputs.get(max_col, eval_inputs.get(model_cot_col, stats['mean_cot'])))
                else:
                    max_col = model_cot_col
                    avg_col = None
                    base_sweep_cot = float(eval_inputs.get(model_cot_col, stats['mean_cot']))

                cot_sweep = np.linspace(base_sweep_cot - 15.0, base_sweep_cot + 15.0, 31)
                rco_sweep_vals = []
                yield_sweep_vals = []

                for temp in cot_sweep:
                    temp_input = eval_inputs.copy()
                    temp_input[max_col] = temp

                    if cot_estimator is not None and avg_col is not None:
                        est_avg_temp = estimate_cot_avg_from_max(temp_input)
                        temp_input[avg_col] = est_avg_temp
                        temp_input[model_cot_col] = est_avg_temp
                    else:
                        temp_input[model_cot_col] = temp

                    temp_df = pd.DataFrame([temp_input])
                    rco_val = float(predict_rco_with_physics_anchor(rco_model, rco_feats, rco_bounds, temp_df)[0]) if rco_model is not None else 6.30
                    rco_sweep_vals.append(rco_val)
                    yield_sweep_vals.append(predict_yields_with_physics(active_pipeline["yield_model_dict"], temp_df)[0] * 100.0)

                rco_sweep_vals = list(np.minimum.accumulate(rco_sweep_vals))

                rco_sweep_vals = list(np.minimum.accumulate(rco_sweep_vals))
                st.markdown("#### 📈 RCO Recovery @ 360°C vs Furnace COT")
                rco_curve_df = pd.DataFrame(
                    {"RCO Rec @ 360 deg C (vol%)": np.round(rco_sweep_vals, 2)},
                    index=np.round(cot_sweep, 1)
                )
                rco_curve_df.index.name = "Furnace COT (deg C)"
                st.line_chart(
                    rco_curve_df,
                    color="#DC2626",
                    x_label="Furnace COT (°C)",
                    y_label="RCO Rec (vol%)"
                )

                # --------------------------------------------------------------
                # PRODUCT YIELDS (6 CUTS WITH LPG) & GRAPHICAL OUTPUTS
                # --------------------------------------------------------------
                st.divider()
                c_left, c_right = st.columns(2)
                with c_left:
                    st.subheader("📦 Product Recovery Yields (6 Cuts)")
                    st.table(pd.DataFrame({
                        "Cut Stream": flow_targets,
                        "Yield (wt%)": [f"{y*100:.2f}%" for y in norm_yields],
                        "Rate (t/h)": [f"{f:.2f}" for f in pred_flows]
                    }))
                    st.metric("Total Mass Out", f"{np.sum(pred_flows):.2f} t/h")

                with c_right:
                    st.subheader("🌡️ Predicted States & Qualities")
                    
                    # Filter out lago_d86_95_degC from UI display
                    filtered_display_states = [
                        (name, f"{val:.2f} °C" if "temp" in name.lower() or "d86" in name.lower() else f"{val:.2f} t/h")
                        for name, val in zip(state_targets, pred_states)
                        if "lago_d86" not in name.lower()
                    ]
                    
                    st.table(pd.DataFrame({
                        "Parameter / Cut Quality": [item[0] for item in filtered_display_states],
                        "Predicted Value": [item[1] for item in filtered_display_states]
                    }))

                st.divider()
                st.subheader("📊 Product Yield Analytics & Dynamic Curves")

                label_map = {
                    'flow_offgas': 'Off-Gas',
                    'flow_lpg': 'LPG',
                    'flow_naphtha': 'Naphtha',
                    'flow_kero': 'Kerosene',
                    'flow_lago': 'LAGO',
                    'flow_residue': 'Atm. Residue'
                }
                display_labels = [label_map.get(col, col) for col in flow_targets]

                plot_df = pd.DataFrame({
                    "Product Cut": display_labels,
                    "Mass Flow (t/h)": pred_flows,
                    "Yield Share (%)": norm_yields * 100.0
                })

                g_col1, g_col2 = st.columns(2)
                with g_col1:
                    st.markdown("**Mass Recovery by Product Cut (t/h)**")
                    st.bar_chart(plot_df.set_index("Product Cut")[["Mass Flow (t/h)"]], color="#0369A1")

                with g_col2:
                    st.markdown("**Yield Fraction Breakdown (% Recovery)**")
                    st.bar_chart(plot_df.set_index("Product Cut")[["Yield Share (%)"]], color="#D97706")

                st.markdown("#### 📈 Dynamic Distillate Cut Yield Curves (Yield % vs COT)")
                sensitivity_df = pd.DataFrame(
                    np.array(yield_sweep_vals), 
                    columns=display_labels, 
                    index=np.round(cot_sweep, 1)
                )
                sensitivity_df.index.name = "Furnace COT (deg C)"
                st.line_chart(
                    sensitivity_df,
                    x_label="Furnace COT (°C)",
                    y_label="Cut Yield (wt%)"
                )
                st.caption("Demonstrates stable mass fractionation across all cuts: Off-Gas and LPG remain flat, while non-linear lift exchanges between Residue and LAGO.")

# ==============================================================================
# PAGE 3: PROTECTED WORKSPACE & HISTORY
# ==============================================================================
elif page == "3. Protected Workspace & History":
    render_hero(
        "Private Client Vault",
        f"🔒 Protected Workspace: {st.session_state['username']}",
        "Manage your isolated trained model artifacts and review timestamped simulation history."
    )
    conn = get_db_connection()
    tab_my_models, tab_my_sims = st.tabs(["📁 My Saved Models", "📜 My Simulation History"])
    with tab_my_models:
        st.subheader("Your Isolated Models")
        my_models = pd.read_sql_query(
            "SELECT id, model_tag, training_rows, created_at, model_path FROM protected_models WHERE username = ? ORDER BY id DESC", 
            conn, 
            params=(st.session_state['username'],)
        )
        if not my_models.empty:
            st.dataframe(my_models[["id", "model_tag", "training_rows", "created_at"]], use_container_width=True)
            
            st.divider()
            st.markdown("#### 🗑️ Delete a Saved Model")
            del_c1, del_c2 = st.columns([3, 1])
            client_model_map = {
                f"ID {row['id']} — Tag: {row['model_tag']} (Trained on: {row['created_at']})": (row['id'], row['model_path'], row['model_tag'])
                for _, row in my_models.iterrows()
            }
            chosen_model_label = del_c1.selectbox(
                "Select Model to Delete:", 
                options=list(client_model_map.keys()),
                key="client_del_model_select"
            )
            with del_c2:
                st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
                delete_btn = st.button("🗑️ Delete Selected Model", type="primary", use_container_width=True)

            if delete_btn:
                target_id, target_path, target_tag = client_model_map[chosen_model_label]
                if target_path and os.path.exists(target_path):
                    try:
                        os.remove(target_path)
                    except Exception as err:
                        st.warning(f"Note: Local file cleanup reported: {err}")
                conn.execute(
                    "DELETE FROM protected_models WHERE id = ? AND username = ?", 
                    (target_id, st.session_state['username'])
                )
                conn.commit()
                sync_file_to_github(DB_PATH, DB_PATH, f"Auto-sync: User {st.session_state['username']} deleted model ID {target_id}")
                st.success(f"Model `{target_tag}` (ID: {target_id}) was permanently deleted.")
                st.rerun()
        else:
            st.info("No saved models.")
    with tab_my_sims:
        st.subheader("Your Saved Simulations")
        my_sims = pd.read_sql_query("SELECT timestamp, inputs_json, outputs_json FROM simulation_history WHERE username = ? ORDER BY timestamp DESC", conn, params=(st.session_state['username'],))
        st.dataframe(my_sims, use_container_width=True) if not my_sims.empty else st.info("No simulations on record.")
    conn.close()

# ==============================================================================
# PAGE 4: ADMIN GOVERNANCE & TELEMETRY
# ==============================================================================
elif page == "🛡️ Admin Audit & Telemetry":
    render_hero(
        "Enterprise Governance",
        "🛡️ Client Governance & Audit Portal",
        "Provision client accounts, inspect or delete vault model artifacts, and monitor access telemetry."
    )
    conn = get_db_connection()
    tab_manage, tab_client_inspect, tab_logs = st.tabs([
        "👥 Client Provisioning & Management", 
        "🔍 Inspect & Delete Client Models", 
        "📍 Access Telemetry"
    ])

    with tab_manage:
        st.subheader("Create Client Account")
        c_u1, c_u2, c_u3 = st.columns([2, 2, 1])
        new_client_user = c_u1.text_input("Username", key="admin_add_u")
        new_client_pass = c_u2.text_input("Password", type="password", key="admin_add_p")
        if c_u3.button("Create Account", type="primary") and new_client_user and new_client_pass:
            ok, msg = create_client_user(new_client_user, new_client_pass)
            st.success(msg) if ok else st.error(msg)
            if ok:
                st.rerun()

        st.divider()
        st.subheader("Manage Existing Client Accounts")
        users_df = pd.read_sql_query("SELECT username, role FROM users ORDER BY role ASC, username ASC", conn)
        
        c_list1, c_list2 = st.columns([3, 2])
        with c_list1:
            st.markdown("**Registered Users List**")
            st.dataframe(users_df, use_container_width=True)

        non_admin_users = [u for u in users_df["username"].tolist() if u != "admin"]
        with c_list2:
            st.markdown("**Account Actions**")
            if non_admin_users:
                selected_user = st.selectbox("Select Client to Manage:", options=non_admin_users, key="admin_sel_client")
                
                new_pwd = st.text_input("New Password", type="password", key="admin_pwd_reset_in")
                if st.button("🔑 Reset Client Password"):
                    if new_pwd.strip():
                        reset_client_password(selected_user, new_pwd)
                        st.success(f"Password reset for `{selected_user}`.")
                    else:
                        st.warning("Please enter a new password.")
                
                st.write("")
                confirm_del = st.checkbox(f"Confirm deletion of `{selected_user}` and all associated models", key="admin_del_confirm_box")
                if st.button("🗑️ Delete Client Account", type="secondary", disabled=not confirm_del):
                    c_models = conn.execute("SELECT model_path FROM protected_models WHERE username = ?", (selected_user,)).fetchall()
                    for m_row in c_models:
                        if m_row[0] and os.path.exists(m_row[0]):
                            try:
                                os.remove(m_row[0])
                            except Exception:
                                pass
                    delete_client_user(selected_user)
                    st.success(f"Client `{selected_user}` and all associated records permanently removed.")
                    st.rerun()
            else:
                st.info("No non-admin client accounts present.")

    with tab_client_inspect:
        st.subheader("Inspect & Delete Client Vault Models")
        users_df = pd.read_sql_query("SELECT username, role FROM users ORDER BY role ASC, username ASC", conn)
        all_clients = [u for u in users_df["username"].tolist() if u != "admin"]
        if all_clients:
            chosen_inspect_user = st.selectbox("Select Client:", options=all_clients, key="admin_inspect_client_sel")
            
            c_mods = pd.read_sql_query(
                "SELECT id, model_tag, training_rows, created_at, model_path FROM protected_models WHERE username = ? ORDER BY id DESC", 
                conn, 
                params=(chosen_inspect_user,)
            )
            
            if not c_mods.empty:
                st.dataframe(c_mods[["id", "model_tag", "training_rows", "created_at"]], use_container_width=True)
                
                st.divider()
                st.markdown("#### 🗑️ Delete Specific Model")
                del_col1, del_col2 = st.columns([3, 1])
                
                model_map = {
                    f"ID {row['id']} — Tag: {row['model_tag']} (Created: {row['created_at']})": (row['id'], row['model_path'])
                    for _, row in c_mods.iterrows()
                }
                
                chosen_label = del_col1.selectbox("Select Model Artifact to Delete:", options=list(model_map.keys()), key="del_model_select")
                
                if del_col2.button("Delete Model", type="primary"):
                    target_id, target_path = model_map[chosen_label]
                    
                    if target_path and os.path.exists(target_path):
                        try:
                            os.remove(target_path)
                        except Exception:
                            pass
                    
                    conn.execute("DELETE FROM protected_models WHERE id = ?", (target_id,))
                    conn.commit()
                    sync_file_to_github(DB_PATH, DB_PATH, f"Auto-sync: Deleted model ID {target_id}")
                    st.success(f"Deleted `{chosen_label}` successfully.")
                    st.rerun()
            else:
                st.info(f"No models saved by `{chosen_inspect_user}`.")
        else:
            st.info("No client accounts found.")

    with tab_logs:
        st.subheader("Global Geolocation Telemetry")
        access_df = pd.read_sql_query("SELECT username, login_time, ip_address, city, region, country FROM access_logs ORDER BY login_time DESC", conn)
        st.dataframe(access_df, use_container_width=True)

    conn.close()

