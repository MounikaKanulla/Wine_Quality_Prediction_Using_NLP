"""Wine Review Rating Estimator - Streamlit app (v2, refreshed interface).
Place this file inside the unzipped app bundle (next to pipeline.py and the models/ folder), then run:
    streamlit run app.py
"""
import os, re, sys, json, time, html, traceback
from pathlib import Path
import numpy as np, pandas as pd, streamlit as st, altair as alt

st.set_page_config(page_title="Wine Review Rating Estimator", page_icon="🍷", layout="wide")
WINE, TEAL, GREY = "#7b2d43", "#2d6a7b", "#9a9a9a"
UP, DOWN = "#2e8b57", "#c0392b"

# ------------------------------------------------------------------ styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700;800&display=swap');

/* ---------- base ---------- */
html,body,[class*="css"],.stApp{font-family:'Inter',-apple-system,'Segoe UI',Roboto,sans-serif}
.stApp{background:radial-gradient(1200px 500px at 10% -10%,#f6e6ea 0%,rgba(246,230,234,0) 60%),radial-gradient(900px 500px at 100% 0%,#f1e4dc 0%,rgba(241,228,220,0) 55%),#fbf7f4}
.block-container{padding-top:1.6rem;max-width:1250px}
header[data-testid="stHeader"]{background:transparent}
footer{visibility:hidden}
h2,h3,[data-testid="stHeading"] h2,[data-testid="stHeading"] h3{font-family:'Playfair Display',Georgia,serif;color:#4a1425;letter-spacing:-.2px}
::selection{background:#e7c3cc;color:#2b2024}
@keyframes rise{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}

/* ---------- hero ---------- */
.hero{position:relative;overflow:hidden;background:linear-gradient(120deg,#3b0f1e 0%,#6a1f35 45%,#a63f57 100%);color:#fff;padding:2rem 2.2rem 1.7rem 2.2rem;border-radius:24px;margin-bottom:1.3rem;box-shadow:0 14px 40px rgba(74,20,37,.30),inset 0 1px 0 rgba(255,255,255,.12);animation:rise .6s ease both}
.hero::before{content:"";position:absolute;right:-60px;top:-80px;width:320px;height:320px;border-radius:50%;background:radial-gradient(circle,rgba(255,255,255,.18) 0%,rgba(255,255,255,0) 70%)}
.hero::after{content:"🍷";position:absolute;right:28px;bottom:-22px;font-size:7.5rem;opacity:.10;transform:rotate(-14deg)}
.hero h1{position:relative;color:#fff !important;margin:0;font-family:'Playfair Display',Georgia,serif;font-size:2.35rem;font-weight:700;letter-spacing:-.4px;padding:0}
.hero p{position:relative;color:#f6e8ec;margin:.55rem 0 1rem 0;font-size:1.03rem;line-height:1.6;max-width:62rem}
.chip{position:relative;display:inline-block;padding:.22rem .85rem;border-radius:999px;font-size:.76rem;font-weight:600;letter-spacing:.02em;margin:0 .45rem .35rem 0;background:rgba(255,255,255,.14);color:#fff;border:1px solid rgba(255,255,255,.30);backdrop-filter:blur(4px);transition:background .2s,transform .2s}
.chip:hover{background:rgba(255,255,255,.26);transform:translateY(-1px)}

/* ---------- cards ---------- */
.card{position:relative;background:linear-gradient(180deg,#ffffff 0%,#fffdfc 100%);color:#2b2024;border:1px solid #eadfe2;border-radius:20px;padding:1.2rem 1.4rem;box-shadow:0 1px 2px rgba(80,30,45,.05),0 10px 28px rgba(80,30,45,.08);margin-bottom:.9rem;animation:rise .45s ease both;transition:transform .2s ease,box-shadow .2s ease}
.card:hover{transform:translateY(-2px);box-shadow:0 2px 4px rgba(80,30,45,.06),0 16px 36px rgba(80,30,45,.12)}
.card::before{content:"";position:absolute;left:0;top:18px;bottom:18px;width:4px;border-radius:0 4px 4px 0;background:linear-gradient(180deg,#b04a5f,#7b2d43)}
.card .lbl{font-size:.74rem;text-transform:uppercase;letter-spacing:.11em;color:#9a7f88;font-weight:700}
.card .note{font-size:.85rem;color:#6d5f65;margin-top:.35rem;line-height:1.55}
.big{font-family:'Playfair Display',Georgia,serif;font-size:3.7rem;font-weight:800;line-height:1.1;background:linear-gradient(120deg,#4a1425,#9b3a52);-webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent;color:#7b2d43}
.big small{font-family:'Inter',sans-serif;font-size:1.15rem;color:#9a7f88;-webkit-text-fill-color:#9a7f88;font-weight:600}
.mid{font-size:2.1rem;font-weight:800;line-height:1.2;color:#2b2024;letter-spacing:-.5px}
.band{display:inline-block;padding:.22rem .85rem;border-radius:999px;color:#fff;font-size:.8rem;font-weight:700;letter-spacing:.03em;margin-left:.8rem;vertical-align:middle;box-shadow:0 3px 10px rgba(0,0,0,.18);-webkit-text-fill-color:#fff}

/* ---------- rating ruler ---------- */
.ruler{position:relative;margin:1.6rem 0 .4rem 0}
.ruler .bar{display:flex;height:16px;border-radius:8px;overflow:hidden;box-shadow:inset 0 1px 3px rgba(0,0,0,.18),0 1px 0 rgba(255,255,255,.8)}
.ruler .seg{height:100%;transition:filter .2s}
.ruler .seg:hover{filter:brightness(1.12)}
.ruler .err{position:absolute;top:-4px;height:24px;border:2px solid #2b2024;border-radius:6px;opacity:.5;box-sizing:border-box;background:rgba(255,255,255,.12)}
.ruler .mk{position:absolute;top:-13px;width:0;height:0;border-left:8px solid transparent;border-right:8px solid transparent;border-top:13px solid #2b2024;transform:translateX(-50%);filter:drop-shadow(0 2px 2px rgba(0,0,0,.28))}
.ruler .mk2{position:absolute;top:1px;width:12px;height:12px;border-radius:50%;background:#fff;border:3px solid #2b2024;transform:translateX(-50%);box-sizing:border-box;box-shadow:0 1px 4px rgba(0,0,0,.3)}
.ruler .ticks{position:relative;height:1.1rem;margin-top:.45rem;font-size:.72rem;color:#9a7f88;font-weight:500}
.ruler .ticks span{position:absolute;transform:translateX(-50%)}
.legend{font-size:.8rem;color:#6d5f65;margin:.3rem 0 .6rem 0}

/* ---------- word highlight ---------- */
.hl{line-height:2.2;font-size:1.06rem;color:#2b2024}
.hl .w{padding:.14rem .3rem;border-radius:7px;transition:transform .15s,box-shadow .15s;cursor:help}
.hl .w:hover{transform:translateY(-1px);box-shadow:0 3px 8px rgba(0,0,0,.15)}
.sw{display:inline-block;width:.8rem;height:.8rem;border-radius:4px;vertical-align:-1px;margin:0 .25rem 0 .6rem}

/* ---------- tabs ---------- */
[data-baseweb="tab-list"]{gap:.35rem;background:rgba(243,233,228,.65);padding:.35rem;border-radius:16px;border:1px solid #eadfe2}
button[data-baseweb="tab"]{font-weight:600;font-size:.97rem;border-radius:12px;padding:.5rem 1rem;height:auto;color:#6d5f65;transition:background .2s,color .2s,box-shadow .2s}
button[data-baseweb="tab"]:hover{background:rgba(255,255,255,.7);color:#4a1425}
button[data-baseweb="tab"][aria-selected="true"]{background:#fff;color:#7b2d43;box-shadow:0 2px 8px rgba(80,30,45,.12)}
[data-baseweb="tab-highlight"],[data-baseweb="tab-border"]{display:none}
[data-baseweb="tab-panel"]{padding-top:1.1rem}

/* ---------- inputs ---------- */
[data-testid="stTextArea"] textarea{background:#fff;border:1.5px solid #eadfe2;border-radius:16px;padding:.9rem 1rem;font-size:1rem;line-height:1.6;box-shadow:0 2px 10px rgba(80,30,45,.05);transition:border-color .2s,box-shadow .2s}
[data-testid="stTextArea"] textarea:focus{border-color:#b04a5f;box-shadow:0 0 0 4px rgba(176,74,95,.15)}
[data-testid="stTextArea"] label p,[data-testid="stMultiSelect"] label p{font-weight:600;color:#4a1425}
[data-baseweb="select"]>div{border-radius:12px;border-color:#eadfe2;background:#fff}
[data-baseweb="tag"]{border-radius:8px;background:#f3e0e5 !important;color:#6a1f35 !important}

/* ---------- buttons ---------- */
.stButton>button{border-radius:12px;border:1.5px solid #e3d3d8;background:#fff;color:#4a1425;font-weight:600;padding:.45rem 1rem;transition:transform .15s,box-shadow .15s,border-color .15s,background .15s}
.stButton>button:hover{border-color:#b04a5f;color:#7b2d43;background:#fdf3f5;transform:translateY(-1px);box-shadow:0 6px 16px rgba(123,45,67,.15)}
.stButton>button:active{transform:translateY(0)}
.stButton>button[kind="primary"],.stButton>button[data-testid="stBaseButton-primary"]{background:linear-gradient(120deg,#6a1f35,#a63f57);color:#fff;border:none;padding:.6rem 1.6rem;font-size:1rem;box-shadow:0 8px 22px rgba(123,45,67,.35)}
.stButton>button[kind="primary"]:hover,.stButton>button[data-testid="stBaseButton-primary"]:hover{background:linear-gradient(120deg,#7b2d43,#b94d66);color:#fff;box-shadow:0 12px 28px rgba(123,45,67,.45)}
.stButton>button[kind="primary"] p,.stButton>button[data-testid="stBaseButton-primary"] p{color:#fff}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"]{background:linear-gradient(180deg,#f7ece8 0%,#f3e9e4 100%);border-right:1px solid #eadfe2}
[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3{font-family:'Playfair Display',Georgia,serif;color:#4a1425}
[data-testid="stSidebar"] .stButton>button{width:100%;text-align:left;justify-content:flex-start;font-weight:500;font-size:.85rem;background:rgba(255,255,255,.75)}

/* ---------- metrics, alerts, tables, charts ---------- */
[data-testid="stMetric"]{background:#fff;border:1px solid #eadfe2;border-radius:18px;padding:.9rem 1.1rem;box-shadow:0 2px 12px rgba(80,30,45,.07)}
[data-testid="stMetricLabel"] p{font-size:.78rem;text-transform:uppercase;letter-spacing:.08em;color:#9a7f88;font-weight:700}
[data-testid="stMetricValue"]{font-weight:800;color:#4a1425}
[data-testid="stAlert"]{border-radius:16px;border:1px solid #eadfe2;box-shadow:0 2px 10px rgba(80,30,45,.05)}
[data-testid="stDataFrame"]{border-radius:16px;overflow:hidden;border:1px solid #eadfe2;box-shadow:0 2px 12px rgba(80,30,45,.06)}
[data-testid="stVegaLiteChart"],[data-testid="stArrowVegaLiteChart"]{background:#fff;border:1px solid #eadfe2;border-radius:18px;padding:.8rem;box-shadow:0 2px 12px rgba(80,30,45,.06)}
[data-testid="stCaptionContainer"]{color:#7d6e74}
hr{border-color:#eadfe2 !important}
[data-testid="stToast"]{border-radius:14px}
[data-testid="stMarkdownContainer"] ul li{margin-bottom:.35rem}
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ locate bundle
def find_bundle():
    here = Path(__file__).resolve().parent
    for c in [os.environ.get("WINE_BUNDLE_DIR"), here, here / "app_bundle"]:
        if c and (Path(c) / "pipeline.py").exists() and (Path(c) / "models").is_dir():
            return Path(c)
    return None

BUNDLE = find_bundle()
if BUNDLE is None:
    st.error("Model files were not found. Put app.py inside the unzipped model bundle "
             "(the folder that contains pipeline.py and a models/ folder), then restart the app.")
    st.stop()
if str(BUNDLE) not in sys.path:
    sys.path.insert(0, str(BUNDLE))
from pipeline import WineRatingPredictor, clean_text, MODEL_FEAT  # noqa: E402

CONFIG = json.load(open(BUNDLE / "app_config.json"))
ENS = json.load(open(BUNDLE / "ensembles.json"))
BASE_KEY, GA_KEY = CONFIG["baseline"], CONFIG["ga"]
EXTRA_KEYS = [k for k in CONFIG["featured"] if k not in (BASE_KEY, GA_KEY) and k in ENS]
AVAILABLE = [m for m in MODEL_FEAT if (BUNDLE / "models" / f"{m}.joblib").exists()]

PRETTY = {"ridge_word_a05": "Ridge · words (α=0.5)", "ridge_word_a2": "Ridge · words (α=2)", "ridge_char": "Ridge · characters",
          "ridge_wc": "Ridge · words+characters", "linsvr_word": "Linear SVR · words", "sgd_enet_word": "SGD elastic-net · words",
          "hgb_svd": "Gradient boosting · SVD", "dl_mlp_word": "Neural net · words", "dl_mlp_word_wide": "Neural net (wide) · words",
          "dl_mlp_char": "Neural net · characters", "dl_mlp_svd": "Neural net · SVD"}
def pm(m): return PRETTY.get(m, m)
def pretty_ens(k):
    n = k.split("|", 1)[1]
    if n == "stack_nnls": return "Baseline: NNLS stacking"
    if n == "equal_cal": return "Equal-weight average (recalibrated)"
    m = re.match(r"GA_cal_lam([\d.]+)", n)
    if m: return "GA ensemble, accuracy-only (λ=0)" if float(m.group(1)) == 0 else f"GA ensemble, cost-aware (λ={m.group(1)})"
    return n
def family(m): return "Neural model" if m.startswith("dl_") else "Linear / classic model"
TYPES = ["Ensemble", "Neural model", "Linear / classic model"]
def tcolor(legend=True):
    return alt.Color("Type:N", scale=alt.Scale(domain=TYPES, range=[WINE, TEAL, GREY]),
                     legend=alt.Legend(orient="bottom", title=None) if legend else None)

# Wine Enthusiast's published rating categories
BANDS = [(80, 83, "Acceptable", "#c9b8be"), (83, 87, "Good", "#d49aa8"), (87, 90, "Very good", "#b9566d"),
         (90, 94, "Excellent", "#8f2f47"), (94, 98, "Superb", "#6a1f35"), (98, 100.01, "Classic", "#3f1120")]
def band_of(v):
    for lo, hi, n, c in BANDS:
        if lo <= v < hi: return n, c
    return BANDS[-1][2], BANDS[-1][3]

# ------------------------------------------------------------------ cached resources
@st.cache_resource(show_spinner="Loading models (first run only, can take a minute)…")
def get_predictor():
    return WineRatingPredictor(str(BUNDLE / "models"), str(BUNDLE / "ensembles.json"))

@st.cache_data(show_spinner=False)
def load_csv(name, **kw):
    p = BUNDLE / name
    return pd.read_csv(p, **kw) if p.exists() else None

@st.cache_resource(show_spinner=False)
def word_feature_names():
    return np.array(get_predictor()._vec("word").get_feature_names_out())

@st.cache_data(show_spinner=False, max_entries=64)
def predict_models_cached(text, models):
    return get_predictor().predict_models([text], list(models))

@st.cache_data(show_spinner=False, max_entries=32)
def predict_many_cached(texts, ens_key):
    P = get_predictor(); e = ENS[ens_key]
    df = P.predict_models(list(texts), e["models"])
    return df[e["models"]].values @ np.array(e["weights"]) + e["intercept"]

TEST = load_csv("test_results.csv", index_col=0)
MAE = float(TEST.loc[GA_KEY, "MAE"]) if TEST is not None and GA_KEY in TEST.index else None

# ------------------------------------------------------------------ helpers
def ens_value(row, key):
    e = ENS[key]
    return float(row[e["models"]].values @ np.array(e["weights"]) + e["intercept"])
def shown(v): return float(np.clip(v, 80, 100))      # training data only contains 80-100

def validate(text):
    errors, warns = [], []
    t = (text or "").strip()
    if not t:
        return None, ["Please enter a wine review."], warns
    if len(t.split()) < 5:
        errors.append("Please enter at least 5 words: very short texts give unreliable estimates.")
    if sum(c.isalpha() for c in t) / max(len(t), 1) < 0.6:
        errors.append("This doesn't look like a written review (too many digits or symbols).")
    if len(t) > 2500:
        t = t[:2500]; warns.append("Your text was longer than 2,500 characters and was shortened.")
    if errors: return None, errors, warns
    if len(t.split()) > 150: warns.append("Reviews in the training data are mostly under 100 words; very long texts are out of distribution.")
    return t, errors, warns

STOP = set("the and with that this for are but not has have had was were its from into than then them they their there which while very more most some such also over under about after before between through your you our can may will would could should been being just only each other these those what when where how who whom why all any both few many much own same too".split())
def content_words(text, n=60):
    return [w for w in dict.fromkeys(re.findall(r"[a-z]{3,}", text.lower())) if w not in STOP][:n]
def remove_words(text, words):
    for w in words: text = re.sub(rf"\b{re.escape(w)}\b", " ", text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip()

def linear_word_contrib(text):
    P = get_predictor()
    if "ridge_word_a05" not in AVAILABLE: return None
    vec, model = P._vec("word"), P._model("ridge_word_a05")
    if not hasattr(model, "coef_"): return None
    x = vec.transform([clean_text(text)])
    if x.nnz == 0: return None
    d = pd.DataFrame({"term": word_feature_names()[x.indices], "points": model.coef_[x.indices] * x.data})
    return d.sort_values("points")

def occlusion(text, ens_key, max_words=25):
    words = content_words(text, max_words)
    if not words: return None
    base = predict_many_cached((text,), ens_key)[0]
    after = predict_many_cached(tuple(remove_words(text, [w]) for w in words), ens_key)
    return pd.DataFrame({"word": words, "change_if_removed": after - base}).sort_values("change_if_removed")

# ------------------------------------------------------------------ html builders
def ruler_html(v, base=None, mae=None):
    seg = "".join(f'<div class="seg" style="flex:{hi - lo};background:{c}" title="{n}"></div>' for lo, hi, n, c in BANDS)
    pos = lambda x: (min(max(x, 80), 100) - 80) / 20 * 100
    err = ""
    if mae:
        l, r = pos(v - mae), pos(v + mae); err = f'<div class="err" style="left:{l:.2f}%;width:{r - l:.2f}%"></div>'
    mkb = f'<div class="mk2" style="left:{pos(base):.2f}%"></div>' if base is not None else ""
    ticks = "".join(f'<span style="left:{pos(t):.1f}%">{t}</span>' for t in (80, 85, 90, 95, 100))
    return f'<div class="ruler"><div class="bar">{seg}</div>{err}{mkb}<div class="mk" style="left:{pos(v):.2f}%"></div><div class="ticks">{ticks}</div></div>'

def score_card(label, v, base=None, mae=None, note=""):
    n, c = band_of(shown(v))
    leg = "▼ GA estimate" + (" &nbsp;○ baseline" if base is not None else "") + (" &nbsp;▭ typical error range" if mae else "")
    return (f'<div class="card"><div class="lbl">{label}</div><div class="big">{shown(v):.1f}<small> / 100</small>'
            f'<span class="band" style="background:{c}">{n}</span></div>{ruler_html(shown(v), shown(base) if base is not None else None, mae)}'
            f'<div class="legend">{leg}</div><div class="note">{note}</div></div>')

def mini_card(label, value, note=""):
    return f'<div class="card"><div class="lbl">{label}</div><div class="mid">{value}</div><div class="note">{note}</div></div>'

def highlight_html(text, contrib):
    m = {t: p for t, p in zip(contrib["term"], contrib["points"]) if " " not in t}
    mx = max([abs(v) for v in m.values()] or [1.0]); out, last = [], 0
    for mt in re.finditer(r"[A-Za-z][A-Za-z'’-]*", text):
        out.append(html.escape(text[last:mt.start()])); w = mt.group(0); p = m.get(w.lower()); last = mt.end()
        if p is None or abs(p) < 0.04 * mx: out.append(html.escape(w)); continue
        a = 0.12 + 0.6 * min(abs(p) / mx, 1.0); rgb = "46,139,87" if p > 0 else "192,57,43"
        out.append(f'<span class="w" style="background:rgba({rgb},{a:.2f})" title="{p:+.2f} pts">{html.escape(w)}</span>')
    out.append(html.escape(text[last:]))
    return f'<div class="card hl">{"".join(out)}</div>'

# ------------------------------------------------------------------ charts (Altair, interactive tooltips)
def votes_chart(items, ref):
    d = pd.DataFrame(items, columns=["Model", "Prediction", "Type"]); d["Prediction"] = d["Prediction"].clip(80, 100)
    d = d.sort_values("Prediction", ascending=False); lo = max(79.0, d.Prediction.min() - 1.5); hi = min(101.0, d.Prediction.max() + 1.5); d["start"] = lo
    xs = alt.Scale(domain=[lo, hi]); y = alt.Y("Model:N", sort=list(d["Model"]), title=None)
    stick = alt.Chart(d).mark_rule(strokeWidth=3, opacity=.4).encode(y=y, x=alt.X("start:Q", scale=xs, title="predicted points"), x2="Prediction:Q", color=tcolor(False))
    dots = alt.Chart(d).mark_circle(size=230, opacity=1).encode(y=y, x=alt.X("Prediction:Q", scale=xs), color=tcolor(),
                                                                tooltip=["Model:N", alt.Tooltip("Prediction:Q", format=".2f"), "Type:N"])
    txt = alt.Chart(d).mark_text(dx=15, align="left", fontSize=11).encode(y=y, x=alt.X("Prediction:Q", scale=xs), text=alt.Text("Prediction:Q", format=".1f"))
    line = alt.Chart(pd.DataFrame({"r": [shown(ref)]})).mark_rule(strokeDash=[5, 4], color=WINE, size=2).encode(x=alt.X("r:Q", scale=xs))
    return (stick + dots + txt + line).properties(height=36 * len(d) + 60, width="container")

def weights_chart(key):
    e = ENS[key]; d = pd.DataFrame({"Model": [pm(m) for m in e["models"]], "Weight": np.round(e["weights"], 3), "Type": [family(m) for m in e["models"]]}).sort_values("Weight", ascending=False)
    return alt.Chart(d).mark_bar(cornerRadiusEnd=4).encode(y=alt.Y("Model:N", sort=list(d["Model"]), title=None), x=alt.X("Weight:Q"), color=tcolor(False),
                                                           tooltip=["Model:N", "Weight:Q", "Type:N"]).properties(height=32 * len(d) + 30, width="container")

def contrib_chart(df, col, label, ycol):
    d = df.copy(); d["Direction"] = np.where(d[col] > 0, "raises estimate", "lowers estimate")
    return alt.Chart(d).mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y(f"{ycol}:N", sort=list(d[ycol]), title=None), x=alt.X(f"{col}:Q", title=label),
        color=alt.Color("Direction:N", scale=alt.Scale(domain=["raises estimate", "lowers estimate"], range=[UP, DOWN]), legend=alt.Legend(orient="bottom", title=None)),
        tooltip=[f"{ycol}:N", alt.Tooltip(f"{col}:Q", format="+.3f")]).properties(height=28 * len(d) + 50, width="container")

# ------------------------------------------------------------------ state + sidebar
for k, v in (("review", ""), ("cmpA", ""), ("cmpB", ""), ("history", [])): st.session_state.setdefault(k, v)

EXAMPLES = {
    "Fresh white": "Bright aromas of green apple, lime and wet stone lead to a crisp, zesty palate with mouthwatering acidity. Elegant and balanced, with a long mineral finish.",
    "Thin red": "Thin and watery on the palate with a sour edge and an odd, vegetal note. The flavors are weak and the finish is short and disappointing.",
    "Rich red": "Dark cherry, cedar and espresso aromas unfold into a velvety, complex palate with polished tannins. Layered and powerful, with a long, spicy finish that lingers beautifully.",
}
def set_text(key, txt): st.session_state[key] = txt
def clear_review(): st.session_state["review"] = ""; st.session_state.pop("result", None)
def fill_compare(): st.session_state["cmpA"] = EXAMPLES["Rich red"]; st.session_state["cmpB"] = EXAMPLES["Thin red"]

with st.sidebar:
    st.header("⚙️ Options")
    default_models = [m for m in ENS[GA_KEY]["models"] if m in AVAILABLE]
    sel_models = st.multiselect("Individual models to display", AVAILABLE, default=default_models, format_func=pm)
    show_extra = st.checkbox("Also show extra ensembles", value=False,
                             help="Adds the equal-weight average and the accuracy-only GA. Loads more models, so it is slower.") if EXTRA_KEYS else False
    st.divider(); st.subheader("🕑 Recent estimates")
    hist_box = st.container()          # filled at the end of the script so it always shows the latest estimate
    st.divider(); st.caption("Models load once and are reused. Your text is processed in memory by this app and is not saved by it.")

# ------------------------------------------------------------------ hero
st.markdown("""
<div class="hero"><h1>🍷 Wine Review Rating Estimator</h1>
<p>Paste a wine review and see the <b>rating (80–100) that reviews written like this tend to receive</b> in a public critic-review dataset.
It estimates language patterns. It is <b>not</b> an objective measure of wine quality.</p>
<span class="chip">Linear models + neural nets</span><span class="chip">Genetic-algorithm ensemble</span>
<span class="chip">~130k reviews</span><span class="chip">Explainable by word</span></div>
""", unsafe_allow_html=True)

tab_pred, tab_comp, tab_cmp, tab_how, tab_lim = st.tabs(["✨ Estimate", "⚖️ Compare two reviews", "📊 Model comparison", "🧠 How it works", "⚠️ Limitations"])

def run_estimate(text, extra_models=()):
    keys = [BASE_KEY, GA_KEY] + (EXTRA_KEYS if show_extra else [])
    keys = [k for k in keys if all(m in AVAILABLE for m in ENS[k]["models"])]
    needed = sorted({m for k in keys for m in ENS[k]["models"]} | set(extra_models))
    t0 = time.perf_counter(); row = predict_models_cached(text, tuple(needed)).iloc[0]
    return dict(text=text, row=row, keys=keys, secs=time.perf_counter() - t0, sel=list(extra_models))

# ------------------------------------------------------------------ tab 1: estimate
with tab_pred:
    st.text_area("Your wine review", key="review", height=140, max_chars=3000,
                 placeholder="e.g. Aromas of ripe plum and violet… velvety tannins… long, spicy finish.")
    nw = len(st.session_state["review"].split())
    c = st.columns([1.2, 1.2, 1.2, 1, 2.4])
    for col, (name, txt) in zip(c, EXAMPLES.items()): col.button(f"Try: {name}", on_click=set_text, args=("review", txt))
    c[3].button("Clear", on_click=clear_review)
    c[4].caption(f"{nw} words" + ("  ·  aim for 20–100 words" if nw < 20 else ""))
    go = st.button("Estimate rating", type="primary")

    if go:
        text, errors, warns = validate(st.session_state["review"])
        for e in errors: st.error(e)
        for w in warns: st.warning(w)
        if text:
            try:
                with st.spinner("Reading the review and asking the models…"):
                    st.session_state["result"] = run_estimate(text, sel_models)
                r = st.session_state["result"]; sc = shown(ens_value(r["row"], GA_KEY))
                hist = [h for h in st.session_state["history"] if h[1] != text]; st.session_state["history"] = [(sc, text)] + hist[:11]
                st.toast("Estimate ready ✨")
            except Exception:
                traceback.print_exc(); st.session_state.pop("result", None)
                st.error("Something went wrong while estimating this review. Please try different text, or restart the app.")

    R = st.session_state.get("result")
    if R:
        row, keys, text = R["row"], R["keys"], R["text"]
        ga_v, base_v = ens_value(row, GA_KEY), ens_value(row, BASE_KEY)
        note = "An <b>estimate</b> of the rating associated with the language in this review, not a measurement of the wine."
        if MAE: note += f" Typical error on held-out reviews: about ±{MAE:.1f} points (shaded box)."
        if abs(ga_v - shown(ga_v)) > 1e-9: note += f" Raw output {ga_v:.1f} was limited to the 80–100 range seen in training."
        a, b = st.columns([2, 1])
        a.markdown(score_card("Estimated rating · GA-optimised ensemble", ga_v, base_v, MAE, note), unsafe_allow_html=True)
        with b:
            st.markdown(mini_card("Baseline stacking", f"{shown(base_v):.1f}", "Standard non-negative least-squares stacking."), unsafe_allow_html=True)
            st.markdown(mini_card("GA − baseline", f"{ga_v - base_v:+.2f} pts", f"Computed in {R['secs']:.1f}s"), unsafe_allow_html=True)

        t_votes, t_recipe, t_words, t_what = st.tabs(["🗳️ Model votes", "🧪 Ensemble recipe", "🔤 Word impact", "✂️ What-if"])
        with t_votes:
            items = [(pm(m), float(row[m]), family(m)) for m in R["sel"] if m in row.index] + [(pretty_ens(k), ens_value(row, k), "Ensemble") for k in keys]
            st.altair_chart(votes_chart(items, ga_v))
            st.caption("Hover a dot for details. The dashed line is the GA ensemble's estimate. Individual models can disagree by a point or more; the ensembles combine them.")
        with t_recipe:
            cols = st.columns(2)
            for col, k in zip(cols, [BASE_KEY, GA_KEY]):
                e = ENS[k]; col.markdown(f"**{pretty_ens(k)}**"); col.altair_chart(weights_chart(k))
                col.caption(f"{len(e['models'])} models · weights sum to {sum(e['weights']):.2f} · intercept {e['intercept']:+.2f}. A sum above 1 means the ensemble stretches predictions to offset the usual shrinkage toward the average.")
        contrib = linear_word_contrib(text)
        with t_words:
            if contrib is None:
                st.info("Word-level view is not available for this input or bundle.")
            else:
                st.markdown('<div class="legend">Hover a highlighted word to see its effect. <span class="sw" style="background:rgba(46,139,87,.55)"></span>raises the estimate'
                            '<span class="sw" style="background:rgba(192,57,43,.55)"></span>lowers it. Single words only; two-word phrases also count (chart).</div>', unsafe_allow_html=True)
                st.markdown(highlight_html(text, contrib), unsafe_allow_html=True)
                top = pd.concat([contrib.head(8), contrib.tail(8)]).drop_duplicates("term")
                st.altair_chart(contrib_chart(top, "points", "contribution in points (linear ridge model)", "term"))
                st.caption("From the linear ridge model inside the ensemble. These are **associations learned from how critics write**, not causes of wine quality. Only words seen in training are counted.")
            if st.checkbox("Also test removing each word from the full GA ensemble (slower)"):
                with st.spinner("Re-scoring the review without each word…"):
                    occ = occlusion(text, GA_KEY)
                if occ is None: st.info("No suitable words to test.")
                else:
                    sel = pd.concat([occ.head(6), occ.tail(6)]).drop_duplicates("word")
                    st.altair_chart(contrib_chart(sel, "change_if_removed", "change in estimate if the word is removed (points)", "word"))
                    st.caption("Positive = removing the word raises the estimate. Words interact, so treat this as a rough guide.")
        with t_what:
            st.markdown("Pick words to **remove** and watch the estimate change. A quick way to see which words the models lean on.")
            opts = content_words(text); chosen = st.multiselect("Words to remove", opts, key=f"whatif_{abs(hash(text))}")
            if chosen:
                new_text = remove_words(text, chosen)
                if len(new_text.split()) < 3: st.info("Too few words left to estimate.")
                else:
                    new_v = float(predict_many_cached((new_text,), GA_KEY)[0])
                    x1, x2 = st.columns(2)
                    x1.metric("Original estimate", f"{shown(ga_v):.1f}")
                    x2.metric("Without the chosen words", f"{shown(new_v):.1f}", delta=f"{new_v - ga_v:+.2f} pts")
                    st.markdown(f'<div class="card hl">{html.escape(new_text)}</div>', unsafe_allow_html=True)
            else:
                st.caption("Nothing selected yet.")

# ------------------------------------------------------------------ tab 2: compare two reviews
with tab_comp:
    st.markdown("Write two reviews (or load examples) and see how the estimates differ.")
    ca, cb = st.columns(2)
    ca.text_area("Review A", key="cmpA", height=130, max_chars=3000)
    cb.text_area("Review B", key="cmpB", height=130, max_chars=3000)
    b1, b2 = st.columns([1, 5])
    b1.button("Load examples", on_click=fill_compare)
    if b2.button("Compare", type="primary"):
        ta, ea, wa = validate(st.session_state["cmpA"]); tb, eb, wb = validate(st.session_state["cmpB"])
        for lab, es in (("A", ea), ("B", eb)):
            for e in es: st.error(f"Review {lab}: {e}")
        if ta and tb:
            try:
                with st.spinner("Estimating both reviews…"):
                    st.session_state["cmp"] = (run_estimate(ta), run_estimate(tb))
            except Exception:
                traceback.print_exc(); st.session_state.pop("cmp", None)
                st.error("Something went wrong while comparing. Please try different text, or restart the app.")
    C = st.session_state.get("cmp")
    if C:
        ra, rb = C; va, vb = ens_value(ra["row"], GA_KEY), ens_value(rb["row"], GA_KEY)
        x, y = st.columns(2)
        x.markdown(score_card("Review A", va, None, MAE), unsafe_allow_html=True); y.markdown(score_card("Review B", vb, None, MAE), unsafe_allow_html=True)
        d = shown(va) - shown(vb)
        who = "A" if d > 0 else "B"
        if MAE and abs(d) < MAE: msg = f"Review {who} is estimated {abs(d):.1f} points higher, <b>within the typical error (±{MAE:.1f})</b>, so treat these as similar."
        else: msg = f"Review {who} is estimated <b>{abs(d):.1f} points higher</b>."
        st.markdown(f'<div class="card"><div class="lbl">Difference</div><div class="mid">{d:+.1f} pts</div><div class="note">{msg}</div></div>', unsafe_allow_html=True)
        ga_models = ENS[GA_KEY]["models"]
        dd = pd.DataFrame([(pm(m), float(r["row"][m]), lab) for lab, r in (("Review A", ra), ("Review B", rb)) for m in ga_models], columns=["Model", "Prediction", "Review"])
        ch = alt.Chart(dd).mark_circle(size=200).encode(y=alt.Y("Model:N", title=None), x=alt.X("Prediction:Q", scale=alt.Scale(zero=False), title="predicted points"),
                 color=alt.Color("Review:N", scale=alt.Scale(domain=["Review A", "Review B"], range=[WINE, TEAL]), legend=alt.Legend(orient="bottom", title=None)),
                 tooltip=["Model:N", alt.Tooltip("Prediction:Q", format=".2f"), "Review:N"]).properties(height=34 * len(ga_models) + 60, width="container")
        st.altair_chart(ch)
        h1, h2 = st.columns(2)
        for col, r in ((h1, ra), (h2, rb)):
            cg = linear_word_contrib(r["text"])
            if cg is not None: col.markdown(highlight_html(r["text"], cg), unsafe_allow_html=True)

# ------------------------------------------------------------------ tab 3: model comparison
with tab_cmp:
    st.subheader("How the models compare on held-out reviews")
    if TEST is None or "RMSE" not in TEST.columns:
        st.info("Evaluation table not included in this bundle.")
    else:
        singles = [m for m in TEST.index if "|" not in m and not m.startswith("ref_") and m in PRETTY]
        ens_k = [k for k in CONFIG["featured"] if k in TEST.index]
        recs = [(pm(m), family(m), TEST.loc[m]) for m in singles] + [(pretty_ens(k), "Ensemble", TEST.loc[k]) for k in ens_k]
        df = pd.DataFrame([dict(Model=n, Type=t, RMSE=r["RMSE"], lo=r.get("RMSE_CI_lo", r["RMSE"]), hi=r.get("RMSE_CI_hi", r["RMSE"]),
                                MAE=r.get("MAE", np.nan), R2=r.get("R2", np.nan), cost=r.get("infer_ms_1k", np.nan)) for n, t, r in recs])
        f1, f2 = st.columns([3, 1])
        show = f1.multiselect("Show", TYPES, default=TYPES); logx = f2.toggle("Log cost axis", value=True)
        d = df[df.Type.isin(show)].sort_values("RMSE")
        if d.empty: st.info("Select at least one group.")
        else:
            y = alt.Y("Model:N", sort=list(d.Model), title=None)
            whisk = alt.Chart(d).mark_rule(strokeWidth=3, opacity=.45).encode(y=y, x=alt.X("lo:Q", scale=alt.Scale(zero=False), title="test RMSE in rating points (lower is better; whiskers = 95% CI)"), x2="hi:Q", color=tcolor(False))
            pts = alt.Chart(d).mark_circle(size=170, opacity=1).encode(y=y, x="RMSE:Q", color=tcolor(),
                     tooltip=["Model:N", "Type:N", alt.Tooltip("RMSE:Q", format=".3f"), alt.Tooltip("lo:Q", format=".3f", title="CI low"), alt.Tooltip("hi:Q", format=".3f", title="CI high"),
                              alt.Tooltip("MAE:Q", format=".3f"), alt.Tooltip("R2:Q", format=".3f")])
            st.altair_chart((whisk + pts).properties(height=30 * len(d) + 70, width="container"))
            dc = d.dropna(subset=["cost"])
            if not dc.empty:
                sc = alt.Chart(dc).mark_circle(size=190, opacity=.9).encode(
                    x=alt.X("cost:Q", scale=alt.Scale(type="log" if logx else "linear"), title="inference cost (ms per 1,000 reviews, incl. feature extraction)"),
                    y=alt.Y("RMSE:Q", scale=alt.Scale(zero=False), title="test RMSE"), color=tcolor(),
                    tooltip=["Model:N", "Type:N", alt.Tooltip("RMSE:Q", format=".3f"), alt.Tooltip("cost:Q", format=".0f", title="ms / 1k")])
                lab = alt.Chart(dc[dc.Type == "Ensemble"]).mark_text(dx=9, align="left", fontSize=10).encode(x="cost:Q", y="RMSE:Q", text="Model:N")
                st.altair_chart((sc + lab).properties(height=340, width="container").interactive())
                st.caption("Scroll to zoom and drag to pan. Lower-left is better: more accurate and cheaper.")
            st.dataframe(d.rename(columns={"lo": "CI low", "hi": "CI high", "cost": "ms / 1k"}).set_index("Model").drop(columns="Type").round(3))
        if GA_KEY in TEST.index and BASE_KEY in TEST.index:
            dlt = TEST.loc[GA_KEY, "RMSE"] - TEST.loc[BASE_KEY, "RMSE"]
            st.info(f"**GA ensemble vs baseline stacking:** test RMSE differs by {dlt:+.4f} points. "
                    + ("That is far smaller than the uncertainty in the estimate: in this study the genetic algorithm matched, but did not beat, standard stacking." if abs(dlt) < 0.01 else "See the project report for how this difference was assessed."))

# ------------------------------------------------------------------ tab 4: how it works
with tab_how:
    st.subheader("How the model works")
    s1, s2, s3 = st.columns(3)
    s1.markdown('<div class="card"><div class="lbl">Step 1</div><div class="mid" style="font-size:1.25rem">Text → numbers</div><div class="note">Minimal cleaning (explicit score mentions masked), then <b>TF-IDF</b> features: word 1–2-grams and character 3–5-grams.</div></div>', unsafe_allow_html=True)
    s2.markdown('<div class="card"><div class="lbl">Step 2</div><div class="mid" style="font-size:1.25rem">Many models vote</div><div class="note">Linear models, gradient boosting and small <b>neural networks</b> each predict a rating.</div></div>', unsafe_allow_html=True)
    s3.markdown('<div class="card"><div class="lbl">Step 3</div><div class="mid" style="font-size:1.25rem">Ensemble blends</div><div class="note">Baseline: <b>non-negative least-squares stacking</b>. Alternative: a <b>genetic algorithm</b> picks members and weights, optionally penalising slow ensembles.</div></div>', unsafe_allow_html=True)
    st.markdown("""
**No retraining here:** the app only loads saved models and applies them.

**Evaluation protocol:** reviews with identical text were kept in the same split, ensembles were tuned only on out-of-fold predictions from development data, and the final numbers come from a test set that was opened once.

**What the study found:** the main accuracy gain came from combining neural and linear models; the genetic algorithm performed about the same as a standard stacking baseline. The word view is an association, not a causal explanation.

**Score bands** shown on the rating ruler follow Wine Enthusiast's published rating categories (Acceptable 80–82, Good 83–86, Very good 87–89, Excellent 90–93, Superb 94–97, Classic 98–100).
""")

# ------------------------------------------------------------------ tab 5: limitations
with tab_lim:
    st.subheader("Limitations and responsible use")
    st.markdown("""
- **Not an objective quality score.** The output estimates how *reviews written like this* were rated by one publication's critics. It says nothing about how a wine actually tastes or how you will like it.
- **Learns critics' language, not wine.** It reflects the writing style, preferences and conventions of the source reviewers. Praise words push scores up regardless of whether they are deserved, and the model can be fooled by flattering text.
- **Narrow range.** Training ratings run only from 80 to 100, so the model never predicts low scores and compresses extremes toward the middle.
- **Confounds.** Review text also carries signals about region, grape, price tier or vintage (for example drinking-window years). Those associations can reflect prestige or reviewer habits rather than quality.
- **One dataset, English only.** Results may not carry over to other critics, languages, or very short or very long texts.
- **Uncertainty.** Typical errors are around a point or more. Differences of a point or less between two reviews are not meaningful.
- **Do not use for** ranking producers, pricing, advertising claims, or any decision affecting people's livelihoods. It is a research and teaching demonstration.
- **Privacy.** This app does not save the text you enter. If you host it publicly, check your hosting provider's logging.
""")

# ------------------------------------------------------------------ sidebar history (rendered last so it is always current)
with hist_box:
    if not st.session_state["history"]: st.caption("Your estimates will appear here. Click one to load it again.")
    for i, (score, txt) in enumerate(st.session_state["history"][:6]):
        st.button(f"{score:.1f} · {txt[:34]}…", key=f"hist{i}", on_click=set_text, args=("review", txt))