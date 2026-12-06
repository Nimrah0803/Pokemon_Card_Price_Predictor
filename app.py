# =====================================================
# POKEMON CARD PRICE PREDICTOR  -  Streamlit app
# Uses: models/pokemon_regression_model.pkl      (USD price)
#       models/pokemon_classification_model.pkl  (Budget / Mid-Range / Premium)
#       models/model_metadata.pkl                (thresholds + feature lists)
#       data/pokemon_prices_2026-01-25.csv       (market data)
# Run:  streamlit run app.py
# =====================================================

from html import escape
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# -----------------------------------------------------
# PAGE CONFIG
# -----------------------------------------------------
st.set_page_config(
    page_title="Pokémon Card Price Predictor",
    page_icon="🎴",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "data" / "pokemon_prices_2026-01-25.csv"
REG_PATH = BASE_DIR / "models" / "pokemon_regression_model.pkl"
CLF_PATH = BASE_DIR / "models" / "pokemon_classification_model.pkl"
META_PATH = BASE_DIR / "models" / "model_metadata.pkl"

CATEGORIES = ["Budget", "Mid-Range", "Premium"]
CAT_COLORS = {
    "Budget": "#14B8A6",     # teal
    "Mid-Range": "#F59E0B",  # amber
    "Premium": "#A78BFA",    # violet
}
CAT_ICONS = {"Budget": "🟢", "Mid-Range": "🟠", "Premium": "🟣"}
CAT_TEXT = {
    "Budget": "Bulk-bin territory. Easy to find and cheap to collect.",
    "Mid-Range": "A solid middle. Worth keeping safe in a sleeve.",
    "Premium": "A chase card. Collectors pay a real premium for this one.",
}

FEATURE_ORDER = [
    "name", "variant", "rarity", "supertype",
    "subtypes", "set_name", "artist", "release_year",
]

# -----------------------------------------------------
# STYLING (CSS)
# -----------------------------------------------------

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'Inter', sans-serif;
}

/* ---------- BLACK / CHARCOAL / TEAL THEME ---------- */
.stApp {
    background:
        radial-gradient(900px 500px at 90% -10%, rgba(20,184,166,.13), transparent 60%),
        radial-gradient(800px 500px at -10% 100%, rgba(56,189,248,.06), transparent 60%),
        #080B0E;
    color: #FFFFFF;
}

header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 3.2rem; padding-bottom: 2rem; max-width: 1240px; }
#MainMenu, footer { visibility: hidden; }

/* ---------- SIDEBAR ---------- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #11191B 0%, #080D0F 100%);
    border-right: 1px solid rgba(20,184,166,.18);
}
section[data-testid="stSidebar"] .block-container { padding-top: 2rem; }

.side-title {
    display:flex; align-items:center; gap:.55rem;
    font-size:1.15rem; font-weight:700; color:#FFFFFF;
    margin:.4rem 0 .7rem;
}
.side-row {
    display:flex; justify-content:space-between; align-items:center;
    padding:.52rem 0; border-bottom:1px dashed rgba(148,163,184,.18);
    font-size:.9rem; color:#A7B4B8;
}
.side-row b { color:#FFFFFF; font-weight:600; }
.side-text { color:#B0BEC2; font-size:.9rem; line-height:1.65; }

/* ---------- HERO ---------- */
.hero {
    position:relative; overflow:hidden; border-radius:26px; padding:2.6rem 3rem;
    background:linear-gradient(120deg, #102C2B 0%, #087E78 52%, #14B8A6 100%);
    box-shadow:0 25px 70px -25px rgba(20,184,166,.35);
    margin-bottom:1.6rem;
}
.hero h1 {
    margin:0 0 1rem; font-size:2.7rem; font-weight:800;
    color:#FFFFFF; letter-spacing:-.02em;
}
.hero p {
    margin:0 0 1.4rem; max-width:720px;
    color:#F0FDFA; font-size:1.08rem; line-height:1.7;
}
.hero p b { color:#FFFFFF; }
.hero .ball { position:absolute; right:7%; top:50%; transform:translateY(-50%); opacity:.55; }

.pill {
    display:inline-block; margin:0 .55rem .4rem 0; padding:.5rem 1.05rem;
    border-radius:999px; background:rgba(0,0,0,.22);
    border:1px solid rgba(255,255,255,.3);
    color:#FFFFFF; font-size:.85rem; font-weight:600;
    backdrop-filter:blur(6px);
}

/* ---------- TABS: FORCE WHITE TEXT + BLACK BACKGROUND ---------- */

div[data-testid="stTabs"] {
    background-color: #000000 !important;
}

div[data-testid="stTabs"] [role="tablist"] {
    background-color: #000000 !important;
    border-bottom: 2px solid #14B8A6 !important;
    gap: 1.4rem !important;
}

div[data-testid="stTabs"] button[role="tab"] {
    background-color: #000000 !important;
    color: #FFFFFF !important;
    border: none !important;
    opacity: 1 !important;
}

div[data-testid="stTabs"] button[role="tab"] *,
div[data-testid="stTabs"] button[role="tab"] p,
div[data-testid="stTabs"] button[role="tab"] span {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    opacity: 1 !important;
}

div[data-testid="stTabs"] button[role="tab"][aria-selected="true"],
div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] * {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    background-color: #000000 !important;
}

/* Active tab underline */
div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
    background-color: #14B8A6 !important;
    height: 3px !important;
}

/* Keep the tab strip black */
div[data-testid="stTabs"] [data-baseweb="tab-list"] {
    background: #000000 !important;
}

/* ---------- PANELS / CARDS ---------- */
div[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius:20px;
}
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div[data-testid="stVerticalBlock"] .panel-title) {
    background:rgba(18,27,29,.92);
    border:1px solid rgba(20,184,166,.16);
    padding:.6rem .9rem 1rem;
}
.panel-title {
    display:flex; align-items:center; gap:.5rem;
    font-size:1.08rem; font-weight:700;
    color:#FFFFFF; margin:.3rem 0 .6rem;
}
.card {
    background:rgba(18,27,29,.95);
    border:1px solid rgba(20,184,166,.16);
    border-radius:20px; padding:1.4rem 1.6rem; margin-bottom:1rem;
}
.kpi {
    text-align:center; background:#121B1D;
    border:1px solid rgba(20,184,166,.18);
    border-radius:18px; padding:1.2rem .8rem;
}
.kpi .lab {
    font-size:.72rem; letter-spacing:.16em; text-transform:uppercase;
    color:#9CAEB1; font-weight:600;
}
.kpi .val {
    font-size:2rem; font-weight:800; color:#FFFFFF;
    margin-top:.35rem; letter-spacing:-.01em;
}
.kpi .sub { font-size:.78rem; color:#91A3A6; margin-top:.15rem; }
.chart-title { font-size:1.05rem; font-weight:700; color:#FFFFFF; margin:1.2rem 0 .2rem; }

/* ---------- RESULT CARD ---------- */
.result {
    text-align:center; border-radius:22px; padding:1.8rem 1.4rem;
    margin-bottom:1rem; border:1px solid;
}
.result .emoji { font-size:2.6rem; }
.result .lab {
    letter-spacing:.28em; font-size:.8rem; font-weight:600;
    color:#D1DCDD; margin:.5rem 0 .2rem; text-transform:uppercase;
}
.result .cat { font-size:3rem; font-weight:800; letter-spacing:-.02em; line-height:1.1; }
.result .price { font-size:1.55rem; font-weight:700; color:#FFFFFF; margin:.55rem 0 .1rem; }
.result .range { font-size:.85rem; color:#D1DCDD; opacity:.9; margin-bottom:.7rem; }
.result .desc { color:#F1F5F5; font-size:.98rem; }

/* ---------- PROBABILITY BARS ---------- */
.prob-row {
    display:flex; align-items:center; gap:1rem;
    margin:.85rem 0; font-size:.95rem; color:#FFFFFF;
}
.prob-row .name { width:88px; }
.prob-row .track {
    flex:1; height:12px; border-radius:99px;
    background:rgba(148,163,184,.16); overflow:hidden;
}
.prob-row .fill { height:100%; border-radius:99px; }
.prob-row .pct { width:46px; text-align:right; font-weight:700; }

/* ---------- DROPDOWNS ---------- */

/* Closed dropdown fields */
div[data-baseweb="select"] > div {
    background-color:#000000 !important;
    border:1px solid #14B8A6 !important;
    border-radius:10px !important;
}

/* Selected value and placeholder */
div[data-baseweb="select"] span,
div[data-baseweb="select"] input,
div[data-baseweb="select"] div,
div[data-baseweb="select"] svg {
    color:#FFFFFF !important;
    fill:#FFFFFF !important;
}

/* Open dropdown menu */
div[data-baseweb="popover"],
div[data-baseweb="popover"] > div,
ul[data-baseweb="menu"],
div[role="listbox"],
div[data-baseweb="select"] ul {
    background-color:#000000 !important;
    color:#FFFFFF !important;
    border:1px solid #14B8A6 !important;
}

/* Every dropdown option */
li[role="option"],
div[role="option"],
li[data-baseweb="option"],
div[data-baseweb="menu"] li {
    background-color:#000000 !important;
    color:#FFFFFF !important;
}

/* Dropdown option text */
li[role="option"] *,
div[role="option"] *,
li[data-baseweb="option"] *,
div[data-baseweb="menu"] li * {
    color:#FFFFFF !important;
}

/* Hovered option */
li[role="option"]:hover,
div[role="option"]:hover,
li[data-baseweb="option"]:hover,
div[data-baseweb="menu"] li:hover {
    background-color:#123B38 !important;
    color:#FFFFFF !important;
}

/* Selected option */
li[aria-selected="true"],
div[role="option"][aria-selected="true"],
li[data-baseweb="option"][aria-selected="true"] {
    background-color:#075E58 !important;
    color:#FFFFFF !important;
}

/* Multiselect tags */
span[data-baseweb="tag"] {
    background-color:#075E58 !important;
    color:#FFFFFF !important;
}
span[data-baseweb="tag"] * { color:#FFFFFF !important; }

/* Input boxes */
div[data-baseweb="input"] > div,
.stNumberInput input,
.stTextInput input {
    background:#000000 !important;
    color:#FFFFFF !important;
    border-radius:10px !important;
    border:1px solid rgba(20,184,166,.45) !important;
}
.stTextInput input::placeholder { color:#AAB8BA !important; }

/* Labels */
label, .stSlider label, .stSelectbox label, .stMultiSelect label {
    color:#FFFFFF !important;
    font-weight:600 !important;
}

/* Slider */
.stSlider [data-baseweb="slider"] div[role="slider"] {
    background:#14B8A6 !important;
    box-shadow:none;
}
.stSlider [data-baseweb="slider"] div[data-testid="stTickBar"] {
    background:#14B8A6 !important;
}

/* ---------- BUTTONS ---------- */
.stButton > button {
    width:100%; border-radius:12px; padding:.7rem 1rem;
    font-weight:600; background:#142123; color:#FFFFFF;
    border:1px solid rgba(20,184,166,.4);
    transition:all .2s ease;
}
.stButton > button:hover {
    border-color:#14B8A6; color:#FFFFFF;
    background:#173B38; transform:translateY(-1px);
}
.stButton > button[kind="primary"] {
    background:linear-gradient(120deg,#087E78,#14B8A6);
    border:none; color:#FFFFFF; font-size:1rem;
    box-shadow:0 12px 30px -12px rgba(20,184,166,.65);
}
.stButton > button[kind="primary"]:hover { filter:brightness(1.12); }

/* ---------- DATAFRAMES / EXPANDER ---------- */
div[data-testid="stDataFrame"] {
    border:1px solid rgba(20,184,166,.2);
    border-radius:14px; overflow:hidden;
}
div[data-testid="stExpander"] {
    background:#121B1D;
    border:1px solid rgba(20,184,166,.2);
    border-radius:14px;
}
div[data-testid="stExpander"] summary,
div[data-testid="stExpander"] summary * {
    color:#FFFFFF !important;
}

/* ---------- GENERAL TEXT / FOOTER ---------- */
.stMarkdown, .stMarkdown p, .stMarkdown li {
    color:#E8F0F0;
}
.footer { text-align:center; color:#8FA3A5; font-size:.82rem; margin-top:2.2rem; }
.muted { color:#AAB8BA; font-size:.9rem; }
/* FORCE TAB LABELS TO WHITE — INCLUDING INACTIVE TABS */
div[data-testid="stTabs"] [role="tab"],
div[data-testid="stTabs"] [role="tab"] *,
div[data-testid="stTabs"] [role="tab"] p,
div[data-testid="stTabs"] [role="tab"] span {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    opacity: 1 !important;
    background-color: transparent !important;
}

/* BLACK TAB STRIP */
div[data-testid="stTabs"] [role="tablist"] {
    background-color: #000000 !important;
}

/* BLACK TAB BUTTONS */
div[data-testid="stTabs"] [role="tab"] {
    background-color: #000000 !important;
}

/* TEAL ACTIVE UNDERLINE */
div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
    background-color: #14B8A6 !important;
    height: 3px !important;
}
/* ---------- ALL DROPDOWN FIELDS: BLACK BACKGROUND ---------- */

/* Main dropdown boxes */
.stApp div[data-baseweb="select"] > div {
    background-color: #000000 !important;
    background: #000000 !important;
    border: 1px solid #14B8A6 !important;
    border-radius: 10px !important;
}

/* Dropdown text */
.stApp div[data-baseweb="select"] *,
.stApp div[data-baseweb="select"] input {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

/* Dropdown arrows */
.stApp div[data-baseweb="select"] svg {
    fill: #FFFFFF !important;
    color: #FFFFFF !important;
}

/* Placeholder text */
.stApp div[data-baseweb="select"] input::placeholder {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

/* Open dropdown menu */
.stApp div[data-baseweb="popover"],
.stApp div[data-baseweb="popover"] ul {
    background-color: #000000 !important;
    color: #FFFFFF !important;
}

/* Dropdown options */
.stApp li[role="option"] {
    background-color: #000000 !important;
    color: #FFFFFF !important;
}

/* Hover option */
.stApp li[role="option"]:hover {
    background-color: #123B38 !important;
    color: #FFFFFF !important;
}

/* Selected multiselect tags */
.stApp span[data-baseweb="tag"] {
    background-color: #075E58 !important;
    color: #FFFFFF !important;
}

/* =====================================================
   FIX: NEWER STREAMLIT VERSIONS BUILD SELECTBOX / MULTISELECT
   WITH REACT ARIA (NO data-baseweb ATTRIBUTES), SO THE RULES
   ABOVE DO NOT REACH THEM. THESE RULES DO. (BLACK FIELDS)
   ===================================================== */

/* The visible field box of every selectbox and multiselect */
.stApp [data-testid="stSelectbox"] .react-aria-ComboBox > [role="group"],
.stApp [data-testid="stMultiSelect"] .react-aria-ComboBox > [role="group"] {
    background: #000000 !important;
    background-color: #000000 !important;
    border: 1px solid #14B8A6 !important;
    border-radius: 10px !important;
    color: #FFFFFF !important;
}

/* Teal glow instead of the default red focus ring */
.stApp [data-testid="stSelectbox"] .react-aria-ComboBox > [role="group"]:focus-within,
.stApp [data-testid="stMultiSelect"] .react-aria-ComboBox > [role="group"]:focus-within {
    border-color: #14B8A6 !important;
    box-shadow: 0 0 0 1px #14B8A6 !important;
}

/* Typed / selected value, placeholder and arrow */
.stApp [data-testid="stSelectbox"] input,
.stApp [data-testid="stMultiSelect"] input {
    background: transparent !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    caret-color: #FFFFFF !important;
}
.stApp [data-testid="stSelectbox"] input::placeholder,
.stApp [data-testid="stMultiSelect"] input::placeholder {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    opacity: .85 !important;
}
.stApp [data-testid="stSelectbox"] button,
.stApp [data-testid="stMultiSelect"] button,
.stApp [data-testid="stSelectbox"] svg,
.stApp [data-testid="stMultiSelect"] svg {
    background: transparent !important;
    color: #FFFFFF !important;
    fill: #FFFFFF !important;
}

/* Open menus (selectbox and multiselect) */
.stApp [data-testid$="VirtualDropdown"],
[data-testid$="VirtualDropdown"],
[data-testid$="VirtualDropdown"] [role="listbox"] {
    background: #000000 !important;
    background-color: #000000 !important;
    color: #FFFFFF !important;
    border-radius: 10px !important;
}
[data-testid$="VirtualDropdown"] [role="option"],
[data-testid$="VirtualDropdown"] [role="option"] * {
    background-color: #000000 !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}
[data-testid$="VirtualDropdown"] [role="option"]:hover,
[data-testid$="VirtualDropdown"] [role="option"][data-focused="true"],
[data-testid$="VirtualDropdown"] [role="option"][data-hovered="true"] {
    background-color: #123B38 !important;
}
[data-testid$="VirtualDropdown"] [role="option"][aria-selected="true"] {
    background-color: #075E58 !important;
}

/* Selected multiselect chips (new markup) */
.stApp [data-testid="stMultiSelect"] [data-tag] {
    background-color: #075E58 !important;
    border-radius: 8px !important;
}
.stApp [data-testid="stMultiSelect"] [data-tag],
.stApp [data-testid="stMultiSelect"] [data-tag] * {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}
.stApp [data-testid="stMultiSelect"] [data-tag] button { background: transparent !important; }

/* Slider min / max labels readable on black */
.stApp [data-testid="stSliderTickBar"],
.stApp [data-testid="stSliderTickBar"] * {
    color: #AAB8BA !important;
}

/* Text box root (search field) */
.stApp [data-testid="stTextInputRootElement"] {
    background: #000000 !important;
    border: 1px solid rgba(20,184,166,.45) !important;
    border-radius: 10px !important;
}

</style>
"""

st.markdown(CSS, unsafe_allow_html=True)


# -----------------------------------------------------
# THEME FALLBACKS (green sliders + black data tables)
# The proper fix is the .streamlit/config.toml file shipped next to this app.
# If that file is missing, the rules below keep the sliders green and the
# canvas-drawn data tables black anyway.
# -----------------------------------------------------
def _theme_option(name):
    try:
        return st.get_option(name)
    except Exception:  # noqa: BLE001
        return None


def _browser_theme():
    try:
        return st.context.theme.type  # "light" / "dark" when no theme is forced
    except Exception:  # noqa: BLE001
        return None


_fallback_css = ""
if str(_theme_option("theme.primaryColor") or "").upper() != "#14B8A6":
    # Shift Streamlit's default red slider track / handle / value to teal
    _fallback_css += (
        '.stApp [data-testid="stSlider"] [role="group"] > div > '
        'div:not([data-testid="stSliderTickBar"]) '
        '{ filter: hue-rotate(184deg) saturate(1.3) brightness(1.45); }'
    )
if _theme_option("theme.base") != "dark" and _browser_theme() == "light":
    # Light system theme and no dark theme file: flip tables to black
    _fallback_css += (
        '.stApp [data-testid="stDataFrame"] '
        '{ filter: invert(1) hue-rotate(180deg); }'
    )
if _fallback_css:
    st.markdown(f"<style>{_fallback_css}</style>", unsafe_allow_html=True)


# -----------------------------------------------------
# LOADERS (cached)
# -----------------------------------------------------
@st.cache_resource(show_spinner="Loading models...")
def load_models():
    reg = joblib.load(REG_PATH)
    clf = joblib.load(CLF_PATH)
    meta = joblib.load(META_PATH)
    return reg, clf, meta


@st.cache_data(show_spinner="Loading dataset...")
def load_data(low: float, high: float) -> pd.DataFrame:
    # Same cleaning steps as main.py
    df = pd.read_csv(DATA_PATH).drop_duplicates()
    df["market_price"] = pd.to_numeric(df["market_price"], errors="coerce")
    df = df.dropna(subset=["market_price"])
    df = df[df["market_price"] > 0].copy()
    df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
    df["release_year"] = df["release_date"].dt.year
    df = df.dropna(subset=["card_id"])
    df["price_category"] = np.select(
        [df["market_price"] <= low, df["market_price"] <= high],
        ["Budget", "Mid-Range"],
        default="Premium",
    )
    return df.reset_index(drop=True)


try:
    reg_model, clf_model, meta = load_models()
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not load the model files: {exc}")
    st.info("Make sure the `models/` folder sits next to app.py and that scikit-learn "
            "is the same version you used to train the models.")
    st.stop()

LOW, HIGH = float(meta["low_threshold"]), float(meta["high_threshold"])
df = load_data(LOW, HIGH)

N_TREES = getattr(reg_model.named_steps["model"], "n_estimators", 0)
N_ENCODED = len(clf_model.named_steps["preprocessing"].get_feature_names_out())
MIN_YEAR, MAX_YEAR = int(df["release_year"].min()), int(df["release_year"].max())

# -----------------------------------------------------
# OPTION LISTS FOR THE FORM
# -----------------------------------------------------
NAMES = sorted(df["name"].dropna().unique().tolist())
VARIANTS = sorted(df["variant"].dropna().unique().tolist())
RARITIES = sorted(df["rarity"].dropna().unique().tolist())
SUPERTYPES = sorted(df["supertype"].dropna().unique().tolist())
SUBTYPES = ["Unknown"] + sorted(df["subtypes"].dropna().unique().tolist())
SETS = sorted(df["set_name"].dropna().unique().tolist())
ARTISTS = ["Unknown"] + sorted(df["artist"].dropna().unique().tolist())


# -----------------------------------------------------
# SESSION STATE + CALLBACKS
# -----------------------------------------------------
def fill_from_row(row: pd.Series) -> None:
    st.session_state["f_name"] = row["name"]
    st.session_state["f_variant"] = row["variant"]
    st.session_state["f_rarity"] = row["rarity"]
    st.session_state["f_supertype"] = row["supertype"]
    st.session_state["f_subtypes"] = row["subtypes"] if pd.notna(row["subtypes"]) else "Unknown"
    st.session_state["f_set"] = row["set_name"]
    st.session_state["f_artist"] = row["artist"] if pd.notna(row["artist"]) else "Unknown"
    st.session_state["f_year"] = int(row["release_year"])


def on_name_change() -> None:
    """When a card name is picked, pre-fill the rest from its latest printing."""
    rows = df[df["name"] == st.session_state["f_name"]]
    if not rows.empty:
        fill_from_row(rows.sort_values("release_date").iloc[-1])


def on_set_change() -> None:
    rows = df[df["set_name"] == st.session_state["f_set"]]
    if not rows.empty:
        st.session_state["f_year"] = int(rows["release_year"].mode().iloc[0])


def load_random_card() -> None:
    fill_from_row(df.sample(1).iloc[0])
    st.session_state.pop("result", None)


if "f_name" not in st.session_state:
    start = df[df["name"] == "Charizard"]
    fill_from_row((start if not start.empty else df).sort_values("release_date").iloc[-1])


# -----------------------------------------------------
# PREDICTION
# -----------------------------------------------------
def _tree_outputs(pipe, X):
    """Run every tree of the forest separately (used for votes / price range)."""
    pre, forest = pipe.named_steps["preprocessing"], pipe.named_steps["model"]
    Xt = pre.transform(X)
    if hasattr(Xt, "tocsr"):
        Xt = Xt.tocsr()
    Xt = Xt.astype(np.float32)
    return Xt, np.array([t.predict(Xt)[0] for t in forest.estimators_])


def run_prediction(card: dict) -> dict:
    X = pd.DataFrame([card])[FEATURE_ORDER]

    # Price (regression, trained on log1p(price))
    price = float(max(np.expm1(reg_model.predict(X)[0]), 0))
    low_p = high_p = None
    try:
        _, tree_log = _tree_outputs(reg_model, X)
        tree_price = np.expm1(tree_log)
        low_p, high_p = np.percentile(tree_price, [10, 90])
    except Exception:  # noqa: BLE001
        pass

    # Category (classification)
    proba = clf_model.predict_proba(X)[0]
    classes = list(clf_model.classes_)
    probs = {c: float(p) for c, p in zip(classes, proba)}
    category = max(probs, key=probs.get)

    votes = None
    try:
        Xt, tree_cls = _tree_outputs(clf_model, X)
        winner_idx = classes.index(category)
        votes = int((tree_cls == winner_idx).sum())
    except Exception:  # noqa: BLE001
        pass

    # Processed (non-zero) features
    try:
        pre = clf_model.named_steps["preprocessing"]
        Xp = pre.transform(X)
        Xp = Xp.toarray()[0] if hasattr(Xp, "toarray") else np.asarray(Xp)[0]
        names = pre.get_feature_names_out()
        nz = pd.DataFrame({"feature": names, "value": Xp})
        nz = nz[nz["value"] != 0].reset_index(drop=True)
    except Exception:  # noqa: BLE001
        nz = pd.DataFrame(columns=["feature", "value"])

    # Similar cards from the dataset
    cand = df[(df["name"] == card["name"]) |
              ((df["rarity"] == card["rarity"]) & (df["variant"] == card["variant"]))].copy()
    cand["_name"] = (cand["name"] == card["name"]).astype(int)
    cand["_var"] = (cand["variant"] == card["variant"]).astype(int)
    cand["_set"] = (cand["set_name"] == card["set_name"]).astype(int)
    cand["_dist"] = (np.log1p(cand["market_price"]) - np.log1p(price)).abs()
    similar = (cand.sort_values(["_name", "_var", "_set", "_dist"],
                                ascending=[False, False, False, True])
               .head(5)[["name", "set_name", "variant", "rarity", "market_price", "price_category"]])

    return dict(card=card, price=price, low=low_p, high=high_p, category=category,
                probs=probs, votes=votes, features=nz, similar=similar)


# -----------------------------------------------------
# HTML HELPERS
# -----------------------------------------------------
def kpi(label: str, value: str, sub: str = "") -> str:
    sub_html = f'<div class="sub">{escape(sub)}</div>' if sub else ""
    return (f'<div class="kpi"><div class="lab">{escape(label)}</div>'
            f'<div class="val">{escape(value)}</div>{sub_html}</div>')


def money(x: float) -> str:
    return f"${x:,.2f}"


def dark_chart(chart: alt.Chart, height: int = 300) -> alt.Chart:
    return (chart.properties(width="container", height=height, background="transparent")
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor="#D1DCDD", titleColor="#D1DCDD", labelFontSize=12,
                            titleFontSize=12, gridColor="rgba(148,163,184,0.15)",
                            domainColor="rgba(148,163,184,0.3)", tickColor="rgba(148,163,184,0.3)")
            .configure_legend(labelColor="#E8F0F0", titleColor="#D1DCDD"))


# -----------------------------------------------------
# SIDEBAR
# -----------------------------------------------------
with st.sidebar:
    st.markdown('<div class="side-title">🎴 About the model</div>', unsafe_allow_html=True)
    rows = [
        ("Algorithm", "Random Forest"),
        ("Trees per model", f"{N_TREES}"),
        ("Input features", f"{len(FEATURE_ORDER)}"),
        ("Encoded features", f"{N_ENCODED:,}"),
        ("Classes", "3"),
        ("Dataset rows", f"{len(df):,}"),
        ("Unique cards", f"{df['card_id'].nunique():,}"),
        ("Sets covered", f"{df['set_name'].nunique()}"),
        ("Years covered", f"{MIN_YEAR}–{MAX_YEAR}"),
    ]
    st.markdown("".join(f'<div class="side-row"><span>{k}</span><b>{v}</b></div>' for k, v in rows),
                unsafe_allow_html=True)

    st.markdown('<div class="side-title" style="margin-top:1.6rem">🎯 How it works</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<div class="side-text">Your card is encoded exactly like the training data. A Random Forest '
        'regressor estimates the market price in USD, and a Random Forest classifier votes for a '
        'price tier: Budget, Mid-Range or Premium.</div>', unsafe_allow_html=True)

    st.markdown(
        f'<div class="side-text" style="margin-top:.9rem">'
        f'<b style="color:#e2e8f0">Tier thresholds</b><br>'
        f'🟢 Budget: up to {money(LOW)}<br>'
        f'🟠 Mid-Range: up to {money(HIGH)}<br>'
        f'🟣 Premium: above {money(HIGH)}</div>', unsafe_allow_html=True)

    st.markdown('<div class="side-title" style="margin-top:1.6rem">🎲 Quick start</div>',
                unsafe_allow_html=True)
    st.button("Load a random card", on_click=load_random_card, key="btn_random")


# -----------------------------------------------------
# HERO
# -----------------------------------------------------
BALL = """
<svg class="ball" width="150" height="150" viewBox="0 0 100 100" xmlns="http://www.w3.org/2000/svg">
  <circle cx="50" cy="50" r="46" fill="rgba(255,255,255,.18)" stroke="rgba(255,255,255,.7)" stroke-width="4"/>
  <path d="M4 50 A46 46 0 0 1 96 50 Z" fill="rgba(239,68,68,.55)"/>
  <line x1="4" y1="50" x2="96" y2="50" stroke="rgba(255,255,255,.7)" stroke-width="4"/>
  <circle cx="50" cy="50" r="13" fill="rgba(15,23,42,.55)" stroke="rgba(255,255,255,.85)" stroke-width="4"/>
  <circle cx="50" cy="50" r="5" fill="rgba(255,255,255,.9)"/>
</svg>
"""
st.markdown(
    f'<div class="hero">{BALL}<h1>Pokémon Card Price Predictor</h1>'
    '<p>Describe a Pokémon card and get an instant market price estimate in USD, plus a price tier: '
    '<b>Budget</b>, <b>Mid-Range</b> or <b>Premium</b>, powered by Random Forest models.</p>'
    '<span class="pill">⚡ Instant prediction</span>'
    '<span class="pill">📊 Confidence breakdown</span>'
    '<span class="pill">🔍 Similar cards</span></div>',
    unsafe_allow_html=True,
)

tab_predict, tab_insights, tab_data = st.tabs(["🎴 Predict", "📊 Market insights", "🗂️ Dataset"])

# =====================================================
# TAB 1 : PREDICT
# =====================================================
with tab_predict:
    with st.container(border=True):
        st.markdown('<div class="panel-title">🃏 Card details</div>', unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        with c1:
            st.selectbox("Card name", NAMES, key="f_name", on_change=on_name_change,
                         help="Picking a name pre-fills the other fields from its latest printing.")
        with c2:
            st.selectbox("Set", SETS, key="f_set", on_change=on_set_change)
        with c3:
            st.slider("Release year", MIN_YEAR, MAX_YEAR, key="f_year")

        c4, c5, c6 = st.columns(3)
        with c4:
            st.selectbox("Rarity", RARITIES, key="f_rarity")
        with c5:
            st.selectbox("Variant / finish", VARIANTS, key="f_variant")
        with c6:
            st.selectbox("Supertype", SUPERTYPES, key="f_supertype")

        c7, c8 = st.columns(2)
        with c7:
            st.selectbox("Subtypes", SUBTYPES, key="f_subtypes")
        with c8:
            st.selectbox("Artist", ARTISTS, key="f_artist")

        go = st.button("🔮 Predict price", type="primary", key="btn_predict")

    if go:
        card = {
            "name": st.session_state["f_name"],
            "variant": st.session_state["f_variant"],
            "rarity": st.session_state["f_rarity"],
            "supertype": st.session_state["f_supertype"],
            "subtypes": st.session_state["f_subtypes"],
            "set_name": st.session_state["f_set"],
            "artist": st.session_state["f_artist"],
            "release_year": st.session_state["f_year"],
        }
        with st.spinner("Asking the forest..."):
            st.session_state["result"] = run_prediction(card)

    res = st.session_state.get("result")
    if res:
        cat = res["category"]
        color = CAT_COLORS[cat]
        conf = res["probs"][cat]
        rng = (f'<div class="range">Likely range {money(res["low"])} – {money(res["high"])}</div>'
               if res["low"] is not None else "")

        st.markdown("<div style='height:.8rem'></div>", unsafe_allow_html=True)
        left, right = st.columns([5, 6])

        with left:
            st.markdown(
                f'<div class="result" style="background:linear-gradient(160deg,{color}59,{color}26);'
                f'border-color:{color}80">'
                f'<div class="emoji">{CAT_ICONS[cat]}</div>'
                f'<div class="lab">Predicted category</div>'
                f'<div class="cat" style="color:{color}">{cat}</div>'
                f'<div class="price">Estimated price: {money(res["price"])}</div>{rng}'
                f'<div class="desc">{CAT_TEXT[cat]}</div></div>',
                unsafe_allow_html=True,
            )
            k1, k2 = st.columns(2)
            k1.markdown(kpi("Confidence", f"{conf:.0%}"), unsafe_allow_html=True)
            votes_txt = f'{res["votes"]}/{N_TREES}' if res["votes"] is not None else "n/a"
            k2.markdown(kpi("Trees voting", votes_txt), unsafe_allow_html=True)

        with right:
            bars = "".join(
                f'<div class="prob-row"><span class="name">{c}</span>'
                f'<div class="track"><div class="fill" style="width:{res["probs"].get(c, 0) * 100:.0f}%;'
                f'background:{CAT_COLORS[c]}"></div></div>'
                f'<span class="pct">{res["probs"].get(c, 0):.0%}</span></div>'
                for c in CATEGORIES
            )
            st.markdown(f'<div class="card"><div class="panel-title">📊 Probability by category</div>{bars}</div>',
                        unsafe_allow_html=True)

            st.markdown('<div class="card" style="padding-bottom:.6rem"><div class="panel-title">'
                        '🔍 Most similar cards in the dataset</div></div>', unsafe_allow_html=True)
            sim = res["similar"].rename(columns={
                "name": "Card", "set_name": "Set", "variant": "Variant", "rarity": "Rarity",
                "market_price": "Market price ($)", "price_category": "Tier"})
            st.dataframe(sim, hide_index=True,
                         column_order=["Card", "Set", "Market price ($)", "Tier", "Variant", "Rarity"],
                         column_config={"Market price ($)": st.column_config.NumberColumn(format="$%.2f")})

        st.markdown("<div style='height:.6rem'></div>", unsafe_allow_html=True)
        with st.expander("🧪 Processed features sent to the model (non-zero only)"):
            st.dataframe(res["features"], hide_index=True)

        st.markdown(f'<div class="muted" style="margin-top:.6rem">Tier cut-offs from training: Budget ≤ {money(LOW)} · '
                    f'Mid-Range ≤ {money(HIGH)} · Premium &gt; {money(HIGH)}. The price estimate and the tier come '
                    f'from two separate models, so they can occasionally disagree near a cut-off.</div>',
                    unsafe_allow_html=True)
    else:
        st.markdown("<div class='muted' style='margin-top:1rem'>Fill in the card details above and press "
                    "<b>Predict price</b>, or use <b>Load a random card</b> in the sidebar.</div>",
                    unsafe_allow_html=True)

# =====================================================
# TAB 2 : MARKET INSIGHTS
# =====================================================
with tab_insights:
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(kpi("Cards analysed", f"{len(df):,}"), unsafe_allow_html=True)
    k2.markdown(kpi("Median price", money(df["market_price"].median()),
                    f'mean {money(df["market_price"].mean())}'), unsafe_allow_html=True)
    k3.markdown(kpi("Avg. release year", f"{df['release_year'].mean():.0f}"), unsafe_allow_html=True)
    top = df.loc[df["market_price"].idxmax()]
    k4.markdown(kpi("Most expensive", money(top["market_price"]), str(top["name"])), unsafe_allow_html=True)

    col_a, col_b = st.columns(2)

    # 1. Median price by rarity
    with col_a:
        st.markdown('<div class="chart-title">Median price by rarity</div>', unsafe_allow_html=True)
        g = (df.groupby("rarity")["market_price"].agg(median="median", cards="size").reset_index())
        g = g[g["cards"] >= 20].sort_values("median", ascending=False).head(15)
        ch = (alt.Chart(g).mark_bar(cornerRadiusEnd=5, color="#14B8A6")
              .encode(x=alt.X("median:Q", title="Median price (USD)"),
                      y=alt.Y("rarity:N", sort="-x", title=None),
                      tooltip=["rarity", alt.Tooltip("median:Q", format="$.2f"), "cards"]))
        st.altair_chart(dark_chart(ch, 380), theme=None)

    # 2. Median price by variant
    with col_b:
        st.markdown('<div class="chart-title">Median price by variant</div>', unsafe_allow_html=True)
        g = df.groupby("variant")["market_price"].agg(median="median", cards="size").reset_index()
        ch = (alt.Chart(g).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
              .encode(x=alt.X("variant:N", sort="-y", title=None, axis=alt.Axis(labelAngle=-30)),
                      y=alt.Y("median:Q", title="Median price (USD)"),
                      color=alt.Color("variant:N", legend=None,
                                      scale=alt.Scale(range=[
                                          "#14B8A6", "#38BDF8", "#0F766E",
                                          "#5EEAD4", "#0E7490", "#99F6E4",
                                          "#67E8F9"
                                      ])),
                      tooltip=["variant", alt.Tooltip("median:Q", format="$.2f"), "cards"]))
        st.altair_chart(dark_chart(ch, 380), theme=None)

    col_c, col_d = st.columns(2)

    # 3. Median price by release year
    with col_c:
        st.markdown('<div class="chart-title">Median price by release year</div>', unsafe_allow_html=True)
        g = df.groupby("release_year")["market_price"].median().reset_index(name="median")
        base = alt.Chart(g).encode(x=alt.X("release_year:O", title="Release year"),
                                   y=alt.Y("median:Q", title="Median price (USD)"),
                                   tooltip=["release_year", alt.Tooltip("median:Q", format="$.2f")])
        ch = base.mark_area(opacity=.25, color="#14B8A6") + base.mark_line(color="#14B8A6", point=True)
        st.altair_chart(dark_chart(ch, 320), theme=None)

    # 4. Tier mix by supertype
    with col_d:
        st.markdown('<div class="chart-title">Price tier mix by supertype</div>', unsafe_allow_html=True)
        g = df.groupby(["supertype", "price_category"]).size().reset_index(name="cards")
        ch = (alt.Chart(g).mark_bar()
              .encode(x=alt.X("supertype:N", title=None, axis=alt.Axis(labelAngle=0)),
                      y=alt.Y("cards:Q", stack="normalize", title="Share of cards", axis=alt.Axis(format="%")),
                      color=alt.Color("price_category:N", title="Tier",
                                      scale=alt.Scale(
                                          domain=CATEGORIES,
                                          range=[CAT_COLORS[c] for c in CATEGORIES]
                                      )),
                      tooltip=["supertype", "price_category", "cards"]))
        st.altair_chart(dark_chart(ch, 320), theme=None)

    st.markdown('<div class="chart-title">Top 10 most expensive listings</div>', unsafe_allow_html=True)
    top10 = (df.nlargest(10, "market_price")[["name", "set_name", "variant", "rarity", "release_year", "market_price"]]
             .rename(columns={"name": "Card", "set_name": "Set", "variant": "Variant", "rarity": "Rarity",
                              "release_year": "Year", "market_price": "Market price ($)"}))
    st.dataframe(top10, hide_index=True,
                 column_config={"Year": st.column_config.NumberColumn(format="%d"),
                                "Market price ($)": st.column_config.NumberColumn(format="$%.2f")})

# =====================================================
# TAB 3 : DATASET
# =====================================================
with tab_data:
    f1, f2, f3, f4 = st.columns([1.1, 1.1, 1, 1.1])
    with f1:
        sel_rarity = st.multiselect("Rarity", RARITIES, placeholder="Choose options")
    with f2:
        sel_cat = st.multiselect("Price category", CATEGORIES, placeholder="Choose options")
    with f3:
        sel_sup = st.multiselect("Supertype", SUPERTYPES, placeholder="Choose options")
    with f4:
        yr = st.slider("Release year", MIN_YEAR, MAX_YEAR, (MIN_YEAR, MAX_YEAR), key="ds_year")

    search = st.text_input("Search card name", placeholder="e.g. Pikachu")

    view = df
    if sel_rarity:
        view = view[view["rarity"].isin(sel_rarity)]
    if sel_cat:
        view = view[view["price_category"].isin(sel_cat)]
    if sel_sup:
        view = view[view["supertype"].isin(sel_sup)]
    view = view[view["release_year"].between(yr[0], yr[1])]
    if search.strip():
        view = view[view["name"].str.contains(search.strip(), case=False, na=False, regex=False)]

    st.markdown(f'<div class="muted" style="margin:.4rem 0 .6rem">Showing {len(view):,} of {len(df):,} cards</div>',
                unsafe_allow_html=True)
    cols = ["name", "set_name", "variant", "rarity", "supertype", "subtypes", "artist",
            "release_year", "market_price", "price_category"]
    st.dataframe(view[cols], hide_index=True, height=480,
                 column_config={"release_year": st.column_config.NumberColumn("release_year", format="%d"),
                                "market_price": st.column_config.NumberColumn("market_price", format="$%.2f")})

# -----------------------------------------------------
# FOOTER
# -----------------------------------------------------
st.markdown('<div class="footer">Built with Streamlit · Random Forest regression + classification · '
            'Predictions are estimates based on the training dataset, not a valuation.</div>',
            unsafe_allow_html=True)