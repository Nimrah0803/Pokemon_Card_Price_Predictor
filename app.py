# =====================================================
# POKÉMON CARD PRICE PREDICTOR  (Streamlit)
#
# Uses your EXISTING, already-trained files (nothing is retrained):
#   models/pokemon_regression_model.pkl      -> price in USD
#   models/pokemon_classification_model.pkl  -> Budget / Mid-Range / Premium
#   models/model_metadata.pkl                -> thresholds + feature lists
#   data/*.csv                               -> market data
#
# Run:  streamlit run app.py
# =====================================================
from __future__ import annotations

import glob
import html as _html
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
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).parent


def find_file(name: str, subdir: str) -> Path:
    """Works whether files sit in a subfolder (models/, data/) or flat next to app.py."""
    for cand in (BASE_DIR / subdir / name, BASE_DIR / name):
        if cand.exists():
            return cand
    return BASE_DIR / subdir / name  # not found: the error message will show this path


REG_PATH = find_file("pokemon_regression_model.pkl", "models")
CLF_PATH = find_file("pokemon_classification_model.pkl", "models")
META_PATH = find_file("model_metadata.pkl", "models")

TIERS = ["Budget", "Mid-Range", "Premium"]
FEATURES = ["name", "variant", "rarity", "supertype", "subtypes", "set_name", "artist", "release_year"]
CATEGORICAL = FEATURES[:-1]

# Palette: warm paper, thick ink outlines, Pokémon-ish primaries
INK, PAPER, MUTED = "#14110F", "#FFF8E7", "#6B6258"
YELLOW, BLUE, RED, MINT = "#FFD60A", "#2B59FF", "#EF233C", "#06D6A0"
TIER_COLOR = {"Budget": MINT, "Mid-Range": YELLOW, "Premium": RED}
TIER_TEXT = {"Budget": INK, "Mid-Range": INK, "Premium": "#FFFFFF"}
TIER_ICON = {"Budget": "🌱", "Mid-Range": "⚡", "Premium": "🔥"}
TIER_FLAVOR = {
    "Budget": "Bulk-bin territory. Easy to find, cheap to collect.",
    "Mid-Range": "A solid middle. Worth a sleeve and a spot in the binder.",
    "Premium": "A chase card. Collectors pay a real premium for this one.",
}

# -----------------------------------------------------
# STYLING
# (Only my own HTML blocks + a few stable widget hooks are styled; the form widgets keep
#  Streamlit's native look and take their colours from .streamlit/config.toml.)
# -----------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700;800&family=Space+Mono:wght@400;700&display=swap');

.stApp {
    font-family: 'Space Grotesk', system-ui, -apple-system, 'Segoe UI', sans-serif;
    background-color: #FFF8E7;
    background-image: radial-gradient(rgba(20,17,15,.11) 1.2px, transparent 1.2px);
    background-size: 22px 22px;
}
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { max-width: 1180px; padding-top: 1.6rem; padding-bottom: 3rem; }

/* ---------- masthead ---------- */
.mast { display:flex; align-items:center; justify-content:space-between; margin-bottom:1.1rem; }
.logo { display:flex; align-items:center; gap:.65rem; font-weight:800; font-size:1.45rem; letter-spacing:-.02em; color:#14110F; }
.tagpill { font-family:'Space Mono',monospace; font-size:.76rem; font-weight:700; color:#14110F;
           border:2px solid #14110F; border-radius:999px; padding:.28rem .85rem; background:#fff; }

/* ---------- hero ---------- */
.hero { display:grid; grid-template-columns:1.55fr 1fr; gap:1rem; align-items:center; background:#FFD60A;
        border:3px solid #14110F; border-radius:24px; box-shadow:8px 8px 0 #14110F; padding:2.2rem 2.4rem; margin-bottom:1.7rem; }
.hero h1 { font-size:3.2rem; line-height:1.04; font-weight:800; letter-spacing:-.03em; margin:0 0 .9rem; padding:0; color:#14110F; }
.hero h1 .hl { background:#14110F; color:#FFD60A; padding:0 .4rem; border-radius:9px; display:inline-block; transform:rotate(-1.5deg); }
.hero p { font-size:1.08rem; line-height:1.6; max-width:540px; margin:0 0 1.1rem; color:#14110F; }
.chip { display:inline-block; margin:0 .45rem .45rem 0; padding:.28rem .75rem; border:2px solid #14110F; border-radius:999px;
        background:#fff; font-family:'Space Mono',monospace; font-size:.76rem; font-weight:700; color:#14110F; }
.deck { position:relative; height:215px; }
.deck .cd { position:absolute; width:132px; height:182px; border:3px solid #14110F; border-radius:14px; box-shadow:5px 5px 0 #14110F;
            display:flex; flex-direction:column; align-items:center; justify-content:center; text-align:center; color:#14110F; font-weight:800; line-height:1.25; }
.deck .e { font-size:2.5rem; }
.deck .t { font-size:.95rem; margin-top:.3rem; }
.deck .p { font-family:'Space Mono',monospace; font-size:.74rem; font-weight:700; margin-top:.25rem; }
.cd1 { left:2%;  top:20px; transform:rotate(-12deg); background:#06D6A0; }
.cd2 { left:31%; top:4px;  transform:rotate(-1deg);  background:#fff; z-index:2; }
.cd3 { left:60%; top:24px; transform:rotate(11deg);  background:#EF233C; color:#fff !important; }

/* ---------- tabs (folder-tab look) ---------- */
.stTabs [role="tablist"] { gap:.5rem; border-bottom:3px solid #14110F; }
.stTabs [role="tab"] { border:3px solid #14110F; border-bottom:none; border-radius:14px 14px 0 0; background:#fff;
                       padding:.6rem 1.2rem; margin-bottom:-3px; }
.stTabs [role="tab"] p { font-weight:700; font-size:1rem; }
.stTabs [role="tab"][aria-selected="true"] { background:#FFD60A; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display:none; }

/* ---------- form panel ---------- */
.st-key-form_panel { background:#fff; border:3px solid #14110F; border-radius:20px; box-shadow:7px 7px 0 #14110F; padding:1.3rem 1.4rem 1.1rem; }
[data-testid="stWidgetLabel"] p { font-weight:700; }

/* ---------- buttons ---------- */
.stButton button, .stDownloadButton button { width:100%; background:#FFD60A; color:#14110F; font-weight:800;
        border:3px solid #14110F; border-radius:12px; box-shadow:4px 4px 0 #14110F; padding:.55rem 1rem; transition:transform .08s, box-shadow .08s; }
.stButton button:hover, .stDownloadButton button:hover { background:#FFE55C; color:#14110F; border-color:#14110F; transform:translate(2px,2px); box-shadow:2px 2px 0 #14110F; }
.stButton button p, .stDownloadButton button p { font-weight:800; }

/* ---------- generic blocks ---------- */
.box { background:#fff; border:3px solid #14110F; border-radius:18px; box-shadow:5px 5px 0 #14110F; padding:1.1rem 1.3rem 1.2rem; margin-bottom:1.2rem; }
.box-h { display:flex; justify-content:space-between; align-items:baseline; gap:1rem; font-weight:800; font-size:1.08rem; margin-bottom:.8rem; color:#14110F; }
.box-h small { font-family:'Space Mono',monospace; font-weight:400; font-size:.74rem; color:#6B6258; text-align:right; }
.sec { font-weight:800; font-size:1.25rem; margin:1.5rem 0 .2rem; color:#14110F; }
.sec-s { color:#6B6258; font-size:.9rem; margin-bottom:.4rem; }
.note { margin-top:.9rem; padding:.55rem .8rem; border:2px dashed #14110F; border-radius:10px; font-size:.86rem; background:#FFF8E7; color:#14110F; }

/* ---------- appraisal slip ---------- */
.slip { border:3px solid #14110F; border-radius:20px; box-shadow:7px 7px 0 #14110F; overflow:hidden; background:#fff; margin-bottom:1.4rem; }
.slip-top { display:flex; justify-content:space-between; align-items:center; padding:.6rem 1.2rem; background:#14110F; color:#FFF8E7;
            font-family:'Space Mono',monospace; font-size:.74rem; letter-spacing:.14em; }
.slip-body { padding:1.3rem 1.5rem 1.4rem; }
.slip-name { font-size:1.65rem; font-weight:800; letter-spacing:-.02em; line-height:1.15; color:#14110F; }
.slip-sub { font-family:'Space Mono',monospace; font-size:.78rem; color:#6B6258; margin-top:.25rem; }
.slip-row { display:flex; align-items:center; justify-content:space-between; gap:1rem; margin:1rem 0 .7rem; flex-wrap:wrap; }
.slip-price { font-size:3.6rem; font-weight:800; letter-spacing:-.04em; line-height:1; color:#14110F; }
.stamp { border:3px solid #14110F; border-radius:12px; padding:.45rem 1rem; font-weight:800; font-size:1.35rem; transform:rotate(4deg);
         box-shadow:3px 3px 0 #14110F; white-space:nowrap; }
.slip-facts { display:flex; flex-wrap:wrap; gap:.45rem; margin-bottom:1rem; }
.fact { border:2px solid #14110F; border-radius:8px; padding:.2rem .6rem; font-size:.82rem; font-weight:600; background:#fff; color:#14110F; }
.slip-desc { font-size:.98rem; margin-bottom:1rem; color:#14110F; }
.stack { display:flex; height:2.2rem; border:3px solid #14110F; border-radius:10px; overflow:hidden; }
.stack span { display:flex; align-items:center; justify-content:center; font-weight:800; font-size:.85rem; border-right:3px solid #14110F; }
.stack span:last-child { border-right:none; }
.legend { display:flex; gap:1rem; flex-wrap:wrap; margin-top:.5rem; font-size:.8rem; color:#6B6258; }
.legend i { display:inline-block; width:.8rem; height:.8rem; border:2px solid #14110F; border-radius:3px; margin-right:.35rem; vertical-align:-1px; }

/* ---------- price ruler ---------- */
.ruler { position:relative; height:34px; border:3px solid #14110F; border-radius:10px; margin:3rem 6px 0; }
.zones { position:absolute; inset:0; overflow:hidden; border-radius:7px; }
.zone { position:absolute; top:0; bottom:0; border-right:3px solid #14110F; }
.band { position:absolute; top:0; bottom:0; background:repeating-linear-gradient(45deg, rgba(20,17,15,.6) 0 4px, rgba(20,17,15,.15) 4px 8px); }
.mk { position:absolute; top:-9px; bottom:-9px; width:5px; background:#14110F; transform:translateX(-50%); border-radius:3px; }
.mk i { position:absolute; bottom:100%; left:50%; transform:translateX(-50%); margin-bottom:5px; background:#14110F; color:#fff; font-style:normal;
        font-family:'Space Mono',monospace; font-weight:700; font-size:.85rem; padding:.15rem .55rem; border-radius:7px; white-space:nowrap; }
.ticks { position:relative; height:1.5rem; margin:8px 6px 0; }
.ticks span { position:absolute; transform:translateX(-50%); font-family:'Space Mono',monospace; font-size:.72rem; color:#6B6258; }

/* ---------- forest dots ---------- */
.dots { display:grid; grid-template-columns:repeat(20, 1fr); gap:5px; }
.dot { aspect-ratio:1/1; border:2px solid #14110F; border-radius:50%; }

/* ---------- comparable cards ---------- */
.grid2 { display:grid; grid-template-columns:1fr 1fr; gap:.8rem; }
.mini { border:2px solid #14110F; border-radius:12px; padding:.75rem .85rem; background:#FFFDF6; }
.mini .tg { display:inline-block; font-size:.68rem; font-weight:800; border:2px solid #14110F; border-radius:6px; padding:0 .45rem; margin-bottom:.4rem; }
.mini b { display:block; font-size:1rem; color:#14110F; }
.mini .s { display:block; font-size:.78rem; color:#6B6258; }
.mini .pr { font-family:'Space Mono',monospace; font-weight:700; font-size:1.15rem; margin-top:.4rem; color:#14110F; }
.mini .d { font-size:.76rem; color:#6B6258; }

/* ---------- KPIs, steps, leaderboard, facts ---------- */
.kpi { border:3px solid #14110F; border-radius:16px; box-shadow:5px 5px 0 #14110F; padding:1rem 1.1rem; margin-bottom:.4rem; color:#14110F; }
.kpi .l { font-family:'Space Mono',monospace; font-size:.7rem; letter-spacing:.12em; text-transform:uppercase; opacity:.75; }
.kpi .v { font-size:2rem; font-weight:800; letter-spacing:-.02em; line-height:1.15; }
.kpi .s { font-size:.8rem; opacity:.75; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.steps { display:grid; grid-template-columns:repeat(3,1fr); gap:1.1rem; margin-bottom:1.3rem; }
.step { border:3px solid #14110F; border-radius:16px; padding:1rem 1.2rem; background:#fff; box-shadow:5px 5px 0 #14110F; color:#14110F; }
.step .n { display:inline-flex; width:2rem; height:2rem; border-radius:50%; border:2px solid #14110F; background:#FFD60A;
           align-items:center; justify-content:center; font-weight:800; margin-bottom:.5rem; }
.step b { display:block; font-size:1.05rem; margin-bottom:.25rem; }
.step span.t { font-size:.9rem; line-height:1.5; }
.lb { display:flex; align-items:center; gap:.9rem; padding:.65rem 0; border-bottom:2px dashed rgba(20,17,15,.2); color:#14110F; }
.lb:last-child { border-bottom:none; }
.rk { width:2.1rem; height:2.1rem; flex:none; border:2px solid #14110F; border-radius:50%; display:flex; align-items:center; justify-content:center; font-weight:800; background:#FFD60A; }
.lb .n { flex:1; min-width:0; }
.lb .n b { display:block; }
.lb .n span { font-size:.8rem; color:#6B6258; }
.lb .v { font-family:'Space Mono',monospace; font-weight:700; font-size:1.05rem; }
.fr { display:flex; justify-content:space-between; gap:1rem; padding:.5rem 0; border-bottom:2px dashed rgba(20,17,15,.2); font-size:.92rem; color:#14110F; }
.fr:last-child { border-bottom:none; }
.fr span { color:#6B6258; }
.fr b { text-align:right; }
.foot { text-align:center; color:#6B6258; font-size:.82rem; margin-top:2.4rem; font-family:'Space Mono',monospace; }

@media (max-width: 820px) {
    .hero { grid-template-columns:1fr; padding:1.6rem 1.3rem; }
    .hero h1 { font-size:2.3rem; }
    .deck { display:none; }
    .steps, .grid2 { grid-template-columns:1fr; }
    .slip-price { font-size:2.8rem; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# -----------------------------------------------------
# SMALL HELPERS
# -----------------------------------------------------
def html(s: str) -> None:
    """Render an HTML snippet. Indentation is collapsed (so markdown never turns it into a code
    block) and '$' is escaped (so markdown never treats prices as LaTeX)."""
    flat = " ".join(line.strip() for line in s.splitlines()).replace("$", "&#36;")
    st.markdown(flat, unsafe_allow_html=True)


def esc(x) -> str:
    return _html.escape(str(x))


def money(x: float) -> str:
    return f"${x:,.2f}"


def classify_price(price: float, low: float, high: float) -> str:
    """Same rule as main.py."""
    if price <= low:
        return "Budget"
    if price <= high:
        return "Mid-Range"
    return "Premium"


def box(title: str, body: str, sub: str = "") -> str:
    return f'<div class="box"><div class="box-h"><span>{title}</span><small>{sub}</small></div>{body}</div>'


def panel(key: str):
    """A keyed container (lets CSS target it). Falls back to a plain bordered one on old Streamlit."""
    try:
        return st.container(key=key)
    except TypeError:
        return st.container(border=True)


# -----------------------------------------------------
# LOADERS (cached)
# -----------------------------------------------------
@st.cache_resource(show_spinner="Loading your trained models…")
def load_models():
    reg = joblib.load(REG_PATH)
    clf = joblib.load(CLF_PATH)
    meta = joblib.load(META_PATH)
    return reg, clf, meta


@st.cache_data(show_spinner="Loading the card dataset…")
def load_data(low: float, high: float) -> pd.DataFrame:
    files = sorted(glob.glob(str(BASE_DIR / "data" / "*.csv"))) or sorted(glob.glob(str(BASE_DIR / "*.csv")))
    if not files:
        raise FileNotFoundError("No .csv file found (looked in data/ and next to app.py)")
    df = pd.read_csv(files[-1]).drop_duplicates()  # same cleaning steps as main.py
    df["market_price"] = pd.to_numeric(df["market_price"], errors="coerce")
    df = df.dropna(subset=["market_price"])
    df = df[df["market_price"] > 0].copy()
    df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
    df["release_year"] = df["release_date"].dt.year
    df["release_year"] = df["release_year"].fillna(df["release_year"].median()).astype(int)
    df = df.dropna(subset=["card_id"])
    for col in ("subtypes", "artist"):  # models impute missing values as "Unknown"
        df[col] = df[col].fillna("Unknown")
    df["price_category"] = df["market_price"].apply(lambda p: classify_price(p, low, high))
    return df.reset_index(drop=True)


try:
    reg_model, clf_model, meta = load_models()
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not load the model files: {exc}")
    st.info("Check that the three .pkl files are in the repo (in `models/` or next to app.py), and that "
            "scikit-learn is the same version you used to train the models.")
    st.stop()

LOW, HIGH = float(meta["low_threshold"]), float(meta["high_threshold"])
try:
    df = load_data(LOW, HIGH)
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not load the dataset: {exc}")
    st.info("Check that the dataset .csv is in the repo (in `data/` or next to app.py).")
    st.stop()

N_TREES = int(getattr(reg_model.named_steps["model"], "n_estimators", 0))
try:
    N_ENCODED = len(clf_model.named_steps["preprocessing"].get_feature_names_out())
except Exception:  # noqa: BLE001
    N_ENCODED = 0
MIN_YEAR, MAX_YEAR = int(df["release_year"].min()), int(df["release_year"].max())


def opts(col: str) -> list[str]:
    return sorted(df[col].dropna().astype(str).unique().tolist(), key=str.lower)


NAMES, VARIANTS, RARITIES = opts("name"), opts("variant"), opts("rarity")
SUPERTYPES, SUBTYPES, SETS, ARTISTS = opts("supertype"), opts("subtypes"), opts("set_name"), opts("artist")


# -----------------------------------------------------
# FORM STATE + CALLBACKS
# -----------------------------------------------------
def fill_from_row(row: pd.Series) -> None:
    st.session_state["f_name"] = str(row["name"])
    st.session_state["f_set"] = str(row["set_name"])
    st.session_state["f_year"] = int(row["release_year"])
    st.session_state["f_rarity"] = str(row["rarity"])
    st.session_state["f_variant"] = str(row["variant"])
    st.session_state["f_supertype"] = str(row["supertype"])
    st.session_state["f_subtypes"] = str(row["subtypes"])
    st.session_state["f_artist"] = str(row["artist"])


def on_name_change() -> None:
    """Picking a card name pre-fills everything else from its latest printing."""
    rows = df[df["name"] == st.session_state["f_name"]]
    if not rows.empty:
        fill_from_row(rows.sort_values("release_date").iloc[-1])


def on_set_change() -> None:
    rows = df[df["set_name"] == st.session_state["f_set"]]
    if not rows.empty:
        st.session_state["f_year"] = int(rows["release_year"].mode().iloc[0])


def load_random_card() -> None:
    fill_from_row(df.sample(1).iloc[0])


if "f_name" not in st.session_state:
    start = df[df["name"] == "Charizard"]
    fill_from_row((start if not start.empty else df).sort_values("release_date").iloc[-1])


# -----------------------------------------------------
# PREDICTION  (uses the saved models as-is)
# -----------------------------------------------------
def _dense(Xt):
    if hasattr(Xt, "toarray"):
        Xt = Xt.toarray()
    return np.asarray(Xt, dtype=np.float32)


@st.cache_data(show_spinner=False, max_entries=256)
def run_prediction(card_values: tuple, _reg, _clf) -> dict:
    X = pd.DataFrame([dict(zip(FEATURES, card_values))])[FEATURES]

    # 1) price (regression model was trained on log1p(price))
    price = float(max(np.expm1(_reg.predict(X)[0]), 0))
    low_p, high_p = price, price
    try:
        Xr = _dense(_reg.named_steps["preprocessing"].transform(X))
        tree_price = np.maximum(np.expm1([t.predict(Xr)[0] for t in _reg.named_steps["model"].estimators_]), 0)
        low_p, high_p = (float(v) for v in np.percentile(tree_price, [10, 90]))
    except Exception:  # noqa: BLE001
        pass

    # 2) tier (classification model)
    proba = _clf.predict_proba(X)[0]
    classes = [str(c) for c in _clf.classes_]
    probs = {c: float(proba[classes.index(c)]) if c in classes else 0.0 for c in TIERS}
    category = max(probs, key=probs.get)

    # 3) how every single tree voted
    votes: list[str] = []
    try:
        forest = _clf.named_steps["model"]
        Xc = _dense(_clf.named_steps["preprocessing"].transform(X))
        for tree in forest.estimators_:
            votes.append(str(forest.classes_[int(np.argmax(tree.predict_proba(Xc)[0]))]))
    except Exception:  # noqa: BLE001
        pass

    # 4) non-zero encoded features
    try:
        pre = _clf.named_steps["preprocessing"]
        vec = _dense(pre.transform(X))[0]
        names = pre.get_feature_names_out()
        nz = pd.DataFrame({"feature": [str(n) for n in names], "value": vec})
        nz = nz[nz["value"] != 0].reset_index(drop=True)
    except Exception:  # noqa: BLE001
        nz = pd.DataFrame(columns=["feature", "value"])

    return dict(price=price, low=low_p, high=high_p, category=category, probs=probs, votes=votes, features=nz)


def similar_cards(card: dict, n: int = 4) -> pd.DataFrame:
    """Closest real listings: shared attributes score points, year distance costs a little."""
    weights = {"name": 3.0, "set_name": 2.0, "rarity": 1.5, "variant": 1.5, "subtypes": 1.0, "supertype": 1.0, "artist": 0.5}
    score = pd.Series(0.0, index=df.index)
    for col, w in weights.items():
        score += (df[col] == card[col]).astype(float) * w
    score -= (df["release_year"] - card["release_year"]).abs() * 0.1
    top = df.loc[score.nlargest(n).index].copy()
    top["match"] = (score.loc[top.index] / sum(weights.values())).clip(0, 1)
    return top


@st.cache_data(show_spinner="Scoring the models on held-out cards…")
def evaluate(_reg, _clf, low: float, high: float, n_rows: int):
    """Scores the EXISTING models on the same held-out split used in main.py. No retraining."""
    try:
        from sklearn.metrics import (accuracy_score, confusion_matrix, mean_absolute_error,
                                     mean_squared_error, r2_score)
        from sklearn.model_selection import GroupShuffleSplit

        X, y = df[FEATURES], df["market_price"]
        _, test_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42).split(X, y, groups=df["card_id"]))
        X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]
        pred = np.maximum(np.expm1(_reg.predict(X_test)), 0)
        y_cls = y_test.apply(lambda p: classify_price(p, low, high))
        pred_cls = _clf.predict(X_test)
        pick = np.random.RandomState(0).choice(len(y_test), size=min(1500, len(y_test)), replace=False)
        return {
            "mae": float(mean_absolute_error(y_test, pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
            "r2": float(r2_score(y_test, pred)),
            "r2_log": float(r2_score(np.log1p(y_test), np.log1p(pred))),
            "accuracy": float(accuracy_score(y_cls, pred_cls)),
            "n_test": int(len(y_test)),
            "confusion": confusion_matrix(y_cls, pred_cls, labels=TIERS).tolist(),
            "scatter": [[float(a), float(b)] for a, b in zip(y_test.values[pick], pred[pick])],
        }
    except Exception:  # noqa: BLE001
        return None


EV = evaluate(reg_model, clf_model, LOW, HIGH, len(df))


# -----------------------------------------------------
# CHART HELPER (ink outlines on paper)
# -----------------------------------------------------
def ink_chart(chart, height: int = 320):
    return (chart.properties(width="container", height=height, background="transparent")
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor=INK, titleColor=INK, labelFontSize=12, titleFontSize=12, titleFontWeight=700,
                            gridColor="rgba(20,17,15,0.12)", domainColor=INK, domainWidth=2, tickColor=INK)
            .configure_legend(labelColor=INK, titleColor=INK, labelFontSize=12, symbolStrokeColor=INK)
            .configure_title(color=INK))


TIER_SCALE = alt.Scale(domain=TIERS, range=[MINT, YELLOW, RED])

# -----------------------------------------------------
# MASTHEAD + HERO
# -----------------------------------------------------
BALL = (
    '<svg width="38" height="38" viewBox="0 0 100 100" xmlns="http://www.w3.org/2000/svg">'
    '<circle cx="50" cy="50" r="44" fill="#fff" stroke="#14110F" stroke-width="7"/>'
    '<path d="M6 50 A44 44 0 0 1 94 50 Z" fill="#EF233C" stroke="#14110F" stroke-width="7" stroke-linejoin="round"/>'
    '<line x1="6" y1="50" x2="94" y2="50" stroke="#14110F" stroke-width="7"/>'
    '<circle cx="50" cy="50" r="12" fill="#fff" stroke="#14110F" stroke-width="7"/></svg>'
)
html(f'<div class="mast"><div class="logo">{BALL} Pokémon Card Price Predictor</div>'
     f'<div class="tagpill">Random Forest · scikit-learn</div></div>')

acc_chip = f'<span class="chip">{EV["accuracy"] * 100:.0f}% tier accuracy</span>' if EV else ""
html(f"""
<div class="hero">
  <div>
    <h1>What's your card <span class="hl">worth?</span></h1>
    <p>Pick a card, tweak the details, and two Random Forest models appraise it on the spot:
       a market price in USD <b>and</b> a price tier.</p>
    <span class="chip">{len(df):,} listings</span><span class="chip">{df['card_id'].nunique():,} cards</span>
    <span class="chip">{df['set_name'].nunique()} sets</span><span class="chip">{MIN_YEAR}–{MAX_YEAR}</span>{acc_chip}
  </div>
  <div class="deck">
    <div class="cd cd1"><div class="e">🌱</div><div class="t">Budget</div><div class="p">up to {money(LOW)}</div></div>
    <div class="cd cd2"><div class="e">⚡</div><div class="t">Mid-Range</div><div class="p">up to {money(HIGH)}</div></div>
    <div class="cd cd3"><div class="e">🔥</div><div class="t">Premium</div><div class="p">over {money(HIGH)}</div></div>
  </div>
</div>
""")

tab_app, tab_market, tab_vault, tab_hood = st.tabs(["🔮 Appraise", "📈 Market lab", "🗃️ Card vault", "⚙️ Under the hood"])

# =====================================================
# TAB 1 : APPRAISE
# =====================================================
with tab_app:
    left, right = st.columns([5, 6], gap="large")

    # ---------------- form ----------------
    with left:
        with panel("form_panel"):
            html('<div class="box-h" style="margin-bottom:.4rem"><span>① Build your card</span>'
                 '<small>the appraisal updates live</small></div>')
            st.button("🎲 Surprise me with a random card", on_click=load_random_card, key="btn_random")
            st.selectbox("Card name", NAMES, key="f_name", on_change=on_name_change,
                         help="Picking a name pre-fills the other fields from that card's latest printing.")
            st.selectbox("Set", SETS, key="f_set", on_change=on_set_change)
            a, b = st.columns(2)
            a.selectbox("Rarity", RARITIES, key="f_rarity")
            b.selectbox("Variant / finish", VARIANTS, key="f_variant")
            a, b = st.columns(2)
            a.selectbox("Supertype", SUPERTYPES, key="f_supertype")
            b.selectbox("Subtypes", SUBTYPES, key="f_subtypes")
            st.selectbox("Artist", ARTISTS, key="f_artist")
            st.slider("Release year", MIN_YEAR, MAX_YEAR, key="f_year")

    card = {
        "name": st.session_state["f_name"], "variant": st.session_state["f_variant"],
        "rarity": st.session_state["f_rarity"], "supertype": st.session_state["f_supertype"],
        "subtypes": st.session_state["f_subtypes"], "set_name": st.session_state["f_set"],
        "artist": st.session_state["f_artist"], "release_year": int(st.session_state["f_year"]),
    }

    try:
        res = run_prediction(tuple(card[f] for f in FEATURES), reg_model, clf_model)
    except Exception as exc:  # noqa: BLE001
        res = None
        with right:
            st.error(f"Prediction failed: {exc}")

    # ---------------- results ----------------
    if res:
        cat, col = res["category"], TIER_COLOR[res["category"]]
        probs, votes = res["probs"], res["votes"]
        price_tier = classify_price(res["price"], LOW, HIGH)
        n_for = sum(1 for v in votes if v == cat)

        segs = "".join(
            f'<span style="width:{probs[c] * 100:.2f}%;background:{TIER_COLOR[c]};color:{TIER_TEXT[c]}">'
            f'{probs[c] * 100:.0f}%</span>' if probs[c] >= 0.09 else
            f'<span style="width:{probs[c] * 100:.2f}%;background:{TIER_COLOR[c]}"></span>'
            for c in TIERS if probs[c] > 0)
        legend = "".join(f'<span><i style="background:{TIER_COLOR[c]}"></i>{c} {probs[c] * 100:.0f}%</span>' for c in TIERS)
        trees_fact = f'<span class="fact">🌲 {n_for}/{len(votes)} trees agree</span>' if votes else ""
        disagree = ""
        if price_tier != cat:
            disagree = (f'<div class="note">Heads up: the price model\'s estimate ({money(res["price"])}) sits in the '
                        f'<b>{price_tier}</b> band, but the classifier votes <b>{cat}</b>. They are two separate models, '
                        f'so this happens near a cut-off.</div>')

        with right:
            html(f"""
            <div class="slip">
              <div class="slip-top"><span>🧾 APPRAISAL SLIP</span><span>{esc(card['release_year'])}</span></div>
              <div class="slip-body" style="background:linear-gradient(180deg,{col}40 0%,#ffffff 70%)">
                <div class="slip-name">{esc(card['name'])}</div>
                <div class="slip-sub">{esc(card['set_name'])} · {esc(card['variant'])} · {esc(card['rarity'])}</div>
                <div class="slip-row">
                  <div class="slip-price">{money(res['price'])}</div>
                  <div class="stamp" style="background:{col};color:{TIER_TEXT[cat]}">{TIER_ICON[cat]} {cat.upper()}</div>
                </div>
                <div class="slip-facts">
                  <span class="fact">likely {money(res['low'])} – {money(res['high'])}</span>
                  <span class="fact">confidence {probs[cat] * 100:.0f}%</span>{trees_fact}
                </div>
                <div class="slip-desc">{TIER_FLAVOR[cat]}</div>
                <div class="stack">{segs}</div>
                <div class="legend">{legend}</div>
                {disagree}
              </div>
            </div>
            """)

            # price ruler on a log scale
            lo_l, hi_l = np.log10(0.05), np.log10(5000)

            def pos(x: float) -> float:
                return float(np.clip((np.log10(max(x, 1e-6)) - lo_l) / (hi_l - lo_l) * 100, 0, 100))

            p1, p2 = pos(LOW), pos(HIGH)
            pl, ph, pp = pos(res["low"]), pos(res["high"]), pos(res["price"])
            zones = (f'<div class="zone" style="left:0;width:{p1:.2f}%;background:{MINT}"></div>'
                     f'<div class="zone" style="left:{p1:.2f}%;width:{p2 - p1:.2f}%;background:{YELLOW}"></div>'
                     f'<div class="zone" style="left:{p2:.2f}%;width:{100 - p2:.2f}%;background:{RED};border-right:none"></div>')
            band = f'<div class="band" style="left:{pl:.2f}%;width:{max(ph - pl, 0.8):.2f}%"></div>'
            ticks = "".join(f'<span style="left:{pos(v):.2f}%">{lab}</span>'
                            for v, lab in [(0.1, "$0.10"), (1, "$1"), (10, "$10"), (100, "$100"), (1000, "$1,000")])
            ruler = (f'<div class="ruler"><div class="zones">{zones}{band}</div>'
                     f'<div class="mk" style="left:{pp:.2f}%"><i>{money(res["price"])}</i></div></div>'
                     f'<div class="ticks">{ticks}</div>'
                     f'<div class="legend"><span><i style="background:{MINT}"></i>Budget ≤ {money(LOW)}</span>'
                     f'<span><i style="background:{YELLOW}"></i>Mid-Range ≤ {money(HIGH)}</span>'
                     f'<span><i style="background:{RED}"></i>Premium &gt; {money(HIGH)}</span>'
                     f'<span>▨ likely range</span></div>')
            html(box("📏 Where it lands", ruler, "log scale"))

            # forest dots
            if votes:
                ordered = sorted(votes, key=lambda v: TIERS.index(v) if v in TIERS else 9)
                dots = "".join(f'<div class="dot" style="background:{TIER_COLOR.get(v, "#ccc")}"></div>' for v in ordered)
                counts = "".join(f'<span><i style="background:{TIER_COLOR[c]}"></i>{c}: {votes.count(c)}</span>' for c in TIERS)
                html(box("🌲 How the forest voted", f'<div class="dots">{dots}</div><div class="legend">{counts}</div>',
                         f"1 dot = 1 of {len(votes)} trees"))

            # comparable cards
            sim = similar_cards(card, 4)
            minis = ""
            for r in sim.itertuples():
                delta = (r.market_price / res["price"] - 1) * 100 if res["price"] > 0 else 0
                minis += (f'<div class="mini"><span class="tg" style="background:{TIER_COLOR[r.price_category]};'
                          f'color:{TIER_TEXT[r.price_category]}">{r.price_category}</span>'
                          f'<b>{esc(r.name)}</b><span class="s">{esc(r.set_name)} · {esc(r.variant)}</span>'
                          f'<div class="pr">{money(r.market_price)}</div>'
                          f'<div class="d">{delta:+.0f}% vs your estimate · {r.match * 100:.0f}% match</div></div>')
            html(box("🔍 Comparable cards in the vault", f'<div class="grid2">{minis}</div>', "real listings"))

            with st.expander("🧪 Processed features sent to the model (non-zero only)"):
                st.dataframe(res["features"], hide_index=True)

# =====================================================
# TAB 2 : MARKET LAB
# =====================================================
with tab_market:
    top_row = df.loc[df["market_price"].idxmax()]
    kp = st.columns(4)
    kpis = [("Listings analysed", f"{len(df):,}", f"{df['card_id'].nunique():,} unique cards", YELLOW),
            ("Median price", money(df["market_price"].median()), f"mean {money(df['market_price'].mean())}", "#fff"),
            ("Sets covered", f"{df['set_name'].nunique()}", f"{MIN_YEAR}–{MAX_YEAR}", MINT),
            ("Priciest listing", money(top_row["market_price"]), str(top_row["name"]), "#BFD0FF")]
    for c, (lab, val, sub, bg) in zip(kp, kpis):
        with c:
            html(f'<div class="kpi" style="background:{bg}"><div class="l">{esc(lab)}</div>'
                 f'<div class="v">{esc(val)}</div><div class="s">{esc(sub)}</div></div>')

    # ---- rarity ladder + variants
    c1, c2 = st.columns(2, gap="large")
    with c1:
        html('<div class="sec">Price ladder by rarity</div><div class="sec-s">Bar = middle 50% of listings, dot = median.</div>')
        g = df.groupby("rarity")["market_price"].agg(
            q25=lambda s: s.quantile(0.25), med="median", q75=lambda s: s.quantile(0.75), n="size").reset_index()
        g = g[g["n"] >= 20].sort_values("med", ascending=False).head(14)
        base = alt.Chart(g).encode(y=alt.Y("rarity:N", sort=alt.EncodingSortField(field="med", order="descending"), title=None))
        rule = base.mark_rule(strokeWidth=7, color=INK, strokeCap="round").encode(
            x=alt.X("q25:Q", scale=alt.Scale(type="log"), title="Price (USD, log scale)"), x2="q75:Q")
        dot = base.mark_circle(size=190, color=RED, opacity=1, stroke=INK, strokeWidth=2.5).encode(
            x=alt.X("med:Q", scale=alt.Scale(type="log")),
            tooltip=[alt.Tooltip("rarity:N", title="Rarity"), alt.Tooltip("med:Q", title="Median", format="$,.2f"),
                     alt.Tooltip("q25:Q", title="25th pct", format="$,.2f"), alt.Tooltip("q75:Q", title="75th pct", format="$,.2f"),
                     alt.Tooltip("n:Q", title="Listings")])
        st.altair_chart(ink_chart(rule + dot, 400), theme=None)
    with c2:
        html('<div class="sec">Does the finish matter?</div><div class="sec-s">Median price by variant.</div>')
        g = df.groupby("variant")["market_price"].agg(med="median", n="size").reset_index()
        ch = alt.Chart(g).mark_bar(color=BLUE, stroke=INK, strokeWidth=2.5, cornerRadiusEnd=6).encode(
            y=alt.Y("variant:N", sort="-x", title=None), x=alt.X("med:Q", title="Median price (USD)"),
            tooltip=[alt.Tooltip("variant:N", title="Variant"), alt.Tooltip("med:Q", title="Median", format="$,.2f"),
                     alt.Tooltip("n:Q", title="Listings")])
        st.altair_chart(ink_chart(ch, 400), theme=None)

    # ---- time
    c1, c2 = st.columns(2, gap="large")
    with c1:
        html('<div class="sec">Price by release year</div><div class="sec-s">Line = median, shaded band = middle 50%.</div>')
        yr = df.groupby("release_year")["market_price"].agg(
            q25=lambda s: s.quantile(0.25), med="median", q75=lambda s: s.quantile(0.75)).reset_index()
        band_c = alt.Chart(yr).mark_area(opacity=0.35, color=BLUE).encode(
            x=alt.X("release_year:Q", title="Release year", axis=alt.Axis(format="d")),
            y=alt.Y("q25:Q", scale=alt.Scale(type="log"), title="Price (USD, log scale)"), y2="q75:Q")
        line_c = alt.Chart(yr).mark_line(
            color=INK, strokeWidth=3, point=alt.OverlayMarkDef(filled=True, fill=YELLOW, stroke=INK, strokeWidth=2, size=80)).encode(
            x="release_year:Q", y=alt.Y("med:Q", scale=alt.Scale(type="log")),
            tooltip=[alt.Tooltip("release_year:Q", title="Year", format="d"), alt.Tooltip("med:Q", title="Median", format="$,.2f")])
        st.altair_chart(ink_chart(band_c + line_c, 330), theme=None)
    with c2:
        html('<div class="sec">Tier mix by era</div><div class="sec-s">Share of listings in each tier.</div>')
        tmp = df.copy()
        start_y = (tmp["release_year"] // 5 * 5).astype(int)
        tmp["era"] = start_y.astype(str) + "–" + (start_y + 4).astype(str).str[-2:]
        g = tmp.groupby(["era", "price_category"]).size().reset_index(name="n")
        ch = alt.Chart(g).mark_bar(stroke=INK, strokeWidth=2).encode(
            x=alt.X("era:N", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("n:Q", stack="normalize", title="Share of listings", axis=alt.Axis(format="%")),
            color=alt.Color("price_category:N", title="Tier", scale=TIER_SCALE, sort=TIERS),
            tooltip=[alt.Tooltip("era:N", title="Era"), alt.Tooltip("price_category:N", title="Tier"), alt.Tooltip("n:Q", title="Listings")])
        st.altair_chart(ink_chart(ch, 330), theme=None)

    # ---- sets + heatmap
    c1, c2 = st.columns(2, gap="large")
    with c1:
        html('<div class="sec">Priciest sets</div><div class="sec-s">Median price, sets with 30+ listings.</div>')
        g = df.groupby("set_name")["market_price"].agg(med="median", n="size").reset_index()
        g = g[g["n"] >= 30].nlargest(12, "med")
        ch = alt.Chart(g).mark_bar(color=YELLOW, stroke=INK, strokeWidth=2.5, cornerRadiusEnd=6).encode(
            y=alt.Y("set_name:N", sort="-x", title=None), x=alt.X("med:Q", title="Median price (USD)"),
            tooltip=[alt.Tooltip("set_name:N", title="Set"), alt.Tooltip("med:Q", title="Median", format="$,.2f"),
                     alt.Tooltip("n:Q", title="Listings")])
        st.altair_chart(ink_chart(ch, 400), theme=None)
    with c2:
        html('<div class="sec">Rarity × finish heatmap</div><div class="sec-s">Median price for the most common combinations.</div>')
        top_r = df["rarity"].value_counts().head(8).index.tolist()
        top_v = df["variant"].value_counts().head(5).index.tolist()
        g = (df[df["rarity"].isin(top_r) & df["variant"].isin(top_v)]
             .groupby(["rarity", "variant"])["market_price"].agg(med="median", n="size").reset_index())
        g = g[g["n"] >= 5]
        hb = alt.Chart(g).encode(x=alt.X("variant:N", title=None, axis=alt.Axis(labelAngle=-25)),
                                 y=alt.Y("rarity:N", title=None))
        heat = hb.mark_rect(stroke="#FFF8E7", strokeWidth=3, cornerRadius=6).encode(
            color=alt.Color("med:Q", scale=alt.Scale(type="log", range=["#FFF1B8", RED]), legend=None),
            tooltip=[alt.Tooltip("rarity:N"), alt.Tooltip("variant:N"), alt.Tooltip("med:Q", title="Median", format="$,.2f"),
                     alt.Tooltip("n:Q", title="Listings")])
        txt = hb.mark_text(fontSize=12, fontWeight="bold").encode(
            text=alt.Text("med:Q", format="$.2f"),
            color=alt.condition(alt.datum["med"] > 25, alt.value("white"), alt.value(INK)))
        st.altair_chart(ink_chart(heat + txt, 400), theme=None)

    # ---- leaderboard
    html('<div class="sec">Top 10 most expensive listings</div>')
    rows = ""
    for i, r in enumerate(df.nlargest(10, "market_price").itertuples(), 1):
        rows += (f'<div class="lb"><div class="rk">{i}</div><div class="n"><b>{esc(r.name)}</b>'
                 f'<span>{esc(r.set_name)} · {esc(r.variant)} · {esc(r.rarity)} · {r.release_year}</span></div>'
                 f'<div class="v">{money(r.market_price)}</div></div>')
    html(f'<div class="box" style="padding:.4rem 1.3rem">{rows}</div>')

# =====================================================
# TAB 3 : CARD VAULT
# =====================================================
with tab_vault:
    html('<div class="sec" style="margin-top:.8rem">Browse the dataset</div>'
         '<div class="sec-s">Every listing the models learned from. Filter, sort and download.</div>')
    f1, f2, f3 = st.columns(3)
    q = f1.text_input("Search card name", placeholder="e.g. Pikachu", key="v_q")
    sel_set = f2.multiselect("Set", SETS, placeholder="All sets", key="v_set")
    sel_tier = f3.multiselect("Price tier", TIERS, placeholder="All tiers", key="v_tier")
    g1, g2, g3 = st.columns(3)
    sel_rar = g1.multiselect("Rarity", RARITIES, placeholder="All rarities", key="v_rar")
    yrs = g2.slider("Release year", MIN_YEAR, MAX_YEAR, (MIN_YEAR, MAX_YEAR), key="v_year")
    sort_by = g3.selectbox("Sort by", ["Price: high to low", "Price: low to high", "Name: A to Z", "Newest first"], key="v_sort")

    view = df
    if q.strip():
        view = view[view["name"].str.contains(q.strip(), case=False, na=False, regex=False)]
    if sel_set:
        view = view[view["set_name"].isin(sel_set)]
    if sel_tier:
        view = view[view["price_category"].isin(sel_tier)]
    if sel_rar:
        view = view[view["rarity"].isin(sel_rar)]
    view = view[view["release_year"].between(yrs[0], yrs[1])]
    view = {"Price: high to low": lambda d: d.sort_values("market_price", ascending=False),
            "Price: low to high": lambda d: d.sort_values("market_price"),
            "Name: A to Z": lambda d: d.sort_values("name"),
            "Newest first": lambda d: d.sort_values("release_date", ascending=False)}[sort_by](view)

    html(f'<div class="fact" style="display:inline-block;margin:.4rem 0 .6rem">Showing {len(view):,} of {len(df):,} listings</div>')
    cols = ["name", "set_name", "variant", "rarity", "supertype", "subtypes", "artist",
            "release_year", "market_price", "price_category"]
    shown = view[cols].reset_index(drop=True)
    st.dataframe(shown, hide_index=True, height=480,
                 column_config={"release_year": st.column_config.NumberColumn("release_year", format="%d"),
                                "market_price": st.column_config.NumberColumn("market_price", format="$%.2f")})
    st.download_button("⬇️ Download these rows as CSV", shown.to_csv(index=False).encode("utf-8"),
                       file_name="pokemon_cards_filtered.csv", mime="text/csv", key="v_dl")

# =====================================================
# TAB 4 : UNDER THE HOOD
# =====================================================
with tab_hood:
    html("""
    <div class="sec" style="margin-top:.8rem">How an appraisal works</div>
    <div class="steps">
      <div class="step"><div class="n">1</div><b>Encode</b><span class="t">Your 8 card details are turned into numbers exactly the way the training data was
        (one-hot encoding, rare values grouped, year as a number).</span></div>
      <div class="step"><div class="n">2</div><b>Price</b><span class="t">A Random Forest regressor averages the guesses of its trees to estimate the market
        price in USD. The spread of those guesses gives the likely range.</span></div>
      <div class="step"><div class="n">3</div><b>Tier</b><span class="t">A second Random Forest classifier votes Budget, Mid-Range or Premium. The share of
        votes is the confidence.</span></div>
    </div>
    """)

    c1, c2 = st.columns(2, gap="large")
    reg_f, clf_f = reg_model.named_steps["model"], clf_model.named_steps["model"]
    with c1:
        rows = [("Algorithm", "Random Forest (scikit-learn)"),
                ("Regression model", f"{N_TREES} trees · max depth {getattr(reg_f, 'max_depth', '–')}"),
                ("Classification model", f"{int(getattr(clf_f, 'n_estimators', 0))} trees · balanced class weights"),
                ("Input features", ", ".join(meta.get("features", FEATURES))),
                ("Encoded columns", f"{N_ENCODED:,}"),
                ("Dataset", f"{len(df):,} listings · {df['card_id'].nunique():,} cards"),
                ("Split used in training", "80 / 20, grouped by card id")]
        html(box("🧬 Model card", "".join(f'<div class="fr"><span>{k}</span><b>{esc(v)}</b></div>' for k, v in rows)))
    with c2:
        rows = [("🌱 Budget", f"up to {money(LOW)}"), ("⚡ Mid-Range", f"{money(LOW)} to {money(HIGH)}"),
                ("🔥 Premium", f"above {money(HIGH)}"), ("How cut-offs were set", "33rd / 67th percentile of training prices")]
        html(box("🏷️ Price tiers", "".join(f'<div class="fr"><span>{k}</span><b>{esc(v)}</b></div>' for k, v in rows)))
        html('<div class="note" style="margin-top:0">The price and the tier come from two separate models, '
             'so near a cut-off they can occasionally disagree. Predictions are estimates, not a valuation.</div>')

    if EV:
        html('<div class="sec">Scorecard on unseen cards</div>'
             f'<div class="sec-s">The saved models, scored on the {EV["n_test"]:,} held-out listings from your original 80/20 split (no retraining).</div>')
        m = st.columns(4)
        tiles = [("Tier accuracy", f"{EV['accuracy'] * 100:.1f}%", MINT), ("Price MAE", money(EV["mae"]), YELLOW),
                 ("R² (log price)", f"{EV['r2_log']:.2f}", "#BFD0FF"), ("R² (USD)", f"{EV['r2']:.2f}", "#fff")]
        for c, (lab, val, bg) in zip(m, tiles):
            with c:
                html(f'<div class="kpi" style="background:{bg}"><div class="l">{lab}</div><div class="v">{val}</div></div>')
        html(f'<div class="sec-s" style="margin-top:.6rem">RMSE is {money(EV["rmse"])}. R² in USD is pulled down by a handful of '
             f'very expensive cards; on a log scale (how the model was trained) the fit is much stronger.</div>')

        c1, c2 = st.columns(2, gap="large")
        with c1:
            html('<div class="sec">Actual vs predicted price</div><div class="sec-s">Dashed line = perfect prediction.</div>')
            sc = pd.DataFrame(EV["scatter"], columns=["actual", "predicted"])
            sc = sc[(sc["actual"] > 0) & (sc["predicted"] > 0)]
            ref = pd.DataFrame({"v": [max(float(sc["actual"].min()), 0.02), float(sc["actual"].max())]})
            pts = alt.Chart(sc).mark_circle(size=40, opacity=0.55, color=BLUE, stroke=INK, strokeWidth=0.6).encode(
                x=alt.X("actual:Q", scale=alt.Scale(type="log"), title="Actual (USD, log)"),
                y=alt.Y("predicted:Q", scale=alt.Scale(type="log"), title="Predicted (USD, log)"),
                tooltip=[alt.Tooltip("actual:Q", format="$,.2f"), alt.Tooltip("predicted:Q", format="$,.2f")])
            ln = alt.Chart(ref).mark_line(color=RED, strokeDash=[7, 5], strokeWidth=3).encode(
                x=alt.X("v:Q", scale=alt.Scale(type="log")), y=alt.Y("v:Q", scale=alt.Scale(type="log")))
            st.altair_chart(ink_chart(pts + ln, 360), theme=None)
        with c2:
            html('<div class="sec">Confusion matrix</div><div class="sec-s">Rows = actual tier, columns = predicted tier.</div>')
            cm = pd.DataFrame(EV["confusion"], index=TIERS, columns=TIERS)
            long = cm.reset_index().melt(id_vars="index", var_name="Predicted", value_name="count").rename(columns={"index": "Actual"})
            hb = alt.Chart(long).encode(x=alt.X("Predicted:N", sort=TIERS, axis=alt.Axis(labelAngle=0)),
                                        y=alt.Y("Actual:N", sort=TIERS))
            heat = hb.mark_rect(stroke="#FFF8E7", strokeWidth=3, cornerRadius=8).encode(
                color=alt.Color("count:Q", scale=alt.Scale(range=["#FFF1B8", BLUE]), legend=None))
            txt = hb.mark_text(fontSize=18, fontWeight="bold").encode(
                text="count:Q", color=alt.condition(alt.datum["count"] > 900, alt.value("white"), alt.value(INK)))
            st.altair_chart(ink_chart(heat + txt, 360), theme=None)

html('<div class="foot">Pokémon Card Price Predictor · Random Forest regression + classification · '
     'Predictions are estimates based on the training dataset, not a valuation.</div>')
