"""Streamlit dashboard for the NASA C-MAPSS Remaining Useful Life (RUL) project.

Run from the repository root:  streamlit run src/app.py

Prediction logic lives in ``src/predict.py`` and is used unchanged; this file
only handles presentation, upload and input validation.
"""

import html
import io
import os

import numpy as np
import pandas as pd

import streamlit as st

try:  # `streamlit run src/app.py` puts src/ on the import path
    from predict import predict_rul_from_sequence, prepare_raw_window
    import predict as _predict  # read-only access to the model configuration
except ImportError:  # imported as a package, e.g. from the repository root
    from src.predict import predict_rul_from_sequence, prepare_raw_window
    import src.predict as _predict

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
REQUIRED_STEPS = 30   # time steps the model expects (unchanged requirement)

NAVY = "#0B1F3A"
NAVY_2 = "#12315C"
BLUE = "#2F80ED"
LIGHT_BLUE = "#DCEBFA"
SKY = "#8EC1F5"
WHITE = "#FFFFFF"

# Model configuration is read from the objects predict.py already loaded
# from models/member5/best_configuration.json (no extra file access here).
CONFIG = getattr(_predict, "config", {}) or {}
CFG_INNER = CONFIG.get("configuration", {}) or {}
ALL_FEATURES = list(CONFIG.get("feature_cols", []))
USED_FEATURES = list(CONFIG.get("features_used", []))
RUL_SCALE = float(CONFIG.get("RUL_SCALE", 332.0))

# The demo engines shipped with the repository: one raw CSV window per engine
# plus demo_inputs/catalog.csv, which records the true RUL of each window and
# where that number comes from.
DEMO_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "demo_inputs"
)
DEMO_CATALOG = os.path.join(DEMO_DIR, "catalog.csv")

# Evaluation figures recorded in the project README (section 5.3, Member 6 run).
# They are static, documented values: this app does not recompute them.
RECORDED_METRICS = [
    ("MAE", "17.26", "cycles", "Lower is better"),
    ("RMSE", "22.65", "cycles", "Lower is better"),
    ("R²", "0.703", "", "Higher is better"),
    ("NASA score", "1,690.68", "", "Lower is better"),
]

st.set_page_config(
    page_title="NASA RUL Predictor",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------
# Styling
# --------------------------------------------------------------------------
CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, .stApp, [class*="css"] {{ font-family: 'Inter', 'Segoe UI', system-ui, sans-serif; }}

.stApp {{
    background: linear-gradient(180deg, #F3F8FE 0%, {WHITE} 60%);
    color: {NAVY};
}}
.stApp :where(p, label, li, span, h1, h2, h3) {{ color: {NAVY}; }}
[data-testid="stHeader"] {{ background: transparent; }}
#MainMenu, footer {{ visibility: hidden; }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1250px; }}

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, {NAVY} 0%, {NAVY_2} 100%);
}}
[data-testid="stSidebar"] * {{ color: #E8F1FC !important; }}
.sb-title {{ font-size: 1.15rem; font-weight: 700; letter-spacing: .2px; margin-bottom: .2rem; }}
.sb-sub {{ font-size: .8rem; opacity: .8; margin-bottom: 1rem; }}
.sb-h {{ font-size: .72rem; font-weight: 700; letter-spacing: 1.2px; text-transform: uppercase;
         color: {SKY} !important; margin: 1.2rem 0 .5rem; }}
.sb-row {{ display:flex; justify-content:space-between; gap:.6rem; font-size:.84rem;
           padding: .35rem 0; border-bottom: 1px solid rgba(255,255,255,.10); }}
.sb-row span:first-child {{ opacity: .75; }}
.sb-row span:last-child {{ font-weight: 600; text-align: right; }}
.sb-step {{ font-size: .84rem; margin: .35rem 0; line-height: 1.35; }}

/* ---------- Hero ---------- */
.hero {{
    background: linear-gradient(120deg, {NAVY} 0%, {NAVY_2} 55%, #1D4F91 100%);
    border-radius: 18px; padding: 1.9rem 2.2rem; margin-bottom: 1.4rem;
    box-shadow: 0 10px 30px rgba(11,31,58,.22); position: relative; overflow: hidden;
}}
.hero::after {{
    content:""; position:absolute; right:-60px; top:-60px; width:240px; height:240px;
    border-radius:50%; background: radial-gradient(circle, rgba(142,193,245,.35), transparent 70%);
}}
.hero .tag {{ display:inline-block; font-size:.72rem; font-weight:700; letter-spacing:1.4px;
    text-transform:uppercase; color:{NAVY} !important; background:{SKY};
    padding:.25rem .7rem; border-radius:999px; margin-bottom:.8rem; }}
.hero h1 {{ color:{WHITE} !important; font-size:2.05rem; font-weight:800; margin:0 0 .35rem; padding:0 !important; line-height:1.2; }}
.hero h1 *, .result * {{ color:inherit !important; }}
.hero p {{ color:#CFE3F9 !important; font-size:1rem; margin:0; max-width: 760px; }}

/* ---------- Metric cards ---------- */
.mcard {{
    background:{WHITE}; border:1px solid #D6E6F8; border-radius:14px;
    padding:1rem 1.15rem; height:100%;
    box-shadow:0 2px 10px rgba(47,128,237,.08); border-top:4px solid {BLUE};
}}
.mcard .lbl {{ font-size:.72rem; font-weight:700; letter-spacing:1px; text-transform:uppercase; color:#5B7699 !important; }}
.mcard .val {{ font-size:1.7rem; font-weight:800; color:{NAVY} !important; line-height:1.15; margin:.25rem 0 .1rem; }}
.mcard .val small {{ font-size:.85rem; font-weight:600; color:#5B7699 !important; margin-left:.25rem; }}
.mcard .sub {{ font-size:.8rem; color:#5B7699 !important; }}

/* ---------- Panels ---------- */
.sec {{ display:flex; align-items:center; gap:.6rem; margin: .4rem 0 .7rem; }}
.sec .num {{ background:{NAVY}; color:{WHITE} !important; width:1.7rem; height:1.7rem; border-radius:50%;
    display:flex; align-items:center; justify-content:center; font-size:.85rem; font-weight:700; }}
.sec .ttl {{ font-size:1.15rem; font-weight:700; color:{NAVY} !important; }}
.hint {{ font-size:.88rem; color:#4A6485 !important; margin-bottom:.6rem; }}

[data-testid="stFileUploader"] section, [data-testid="stFileUploaderDropzone"] {{
    background:{WHITE} !important; border:2px dashed {SKY} !important; border-radius:14px !important;
}}
[data-testid="stFileUploader"] section *, [data-testid="stFileUploaderDropzone"] * {{ color:{NAVY} !important; }}
[data-testid="stFileUploader"] button {{ background:{LIGHT_BLUE} !important; border:1px solid {SKY} !important; }}

.stButton > button, [data-testid^="stBaseButton"] {{ border-radius:10px; font-weight:600; }}
button[kind="primary"], [data-testid="stBaseButton-primary"] {{
    background: linear-gradient(120deg, {BLUE}, #1D5FC4) !important; color:{WHITE} !important;
    border:none !important; padding:.65rem 1.4rem !important; font-size:1rem !important;
    box-shadow:0 6px 16px rgba(47,128,237,.35);
}}
button[kind="primary"] *, [data-testid="stBaseButton-primary"] * {{ color:{WHITE} !important; }}

.chips {{ display:flex; flex-wrap:wrap; gap:.5rem; margin:.4rem 0 .9rem; }}
.chip {{ background:{LIGHT_BLUE}; color:{NAVY} !important; border-radius:999px;
    padding:.28rem .75rem; font-size:.8rem; font-weight:600; border:1px solid {SKY}; }}
.chip.ok::before {{ content:"✓ "; color:#1B7F4B; font-weight:800; }}
.chip.bad::before {{ content:"! "; color:#B42318; font-weight:800; }}

/* ---------- Result ---------- */
.result {{
    background: linear-gradient(135deg, {NAVY} 0%, {NAVY_2} 60%, #1D4F91 100%);
    border-radius:18px; padding:1.6rem 1.8rem; box-shadow:0 12px 30px rgba(11,31,58,.25);
}}
.result .lbl {{ color:{SKY} !important; font-size:.78rem; font-weight:700; letter-spacing:1.4px; text-transform:uppercase; }}
.result .big {{ color:{WHITE} !important; font-size:3.6rem; font-weight:800; line-height:1.05; margin:.3rem 0 .1rem; }}
.result .big small {{ font-size:1.2rem; font-weight:600; color:#CFE3F9 !important; margin-left:.4rem; }}
.result .note {{ color:#CFE3F9 !important; font-size:.85rem; margin-top:.9rem; }}
.bar {{ background:rgba(255,255,255,.18); border-radius:999px; height:10px; margin-top:1.1rem; overflow:hidden; }}
.bar > div {{ background:linear-gradient(90deg, {SKY}, {WHITE}); height:100%; border-radius:999px; }}
.bar-lbl {{ display:flex; justify-content:space-between; color:#CFE3F9 !important; font-size:.72rem; margin-top:.35rem; }}

.empty {{
    background:{WHITE}; border:2px dashed #BBD4F0; border-radius:18px; padding:2.2rem 1.5rem;
    text-align:center; color:#4A6485 !important; min-height: 230px;
    display:flex; flex-direction:column; justify-content:center; align-items:center;
}}
.empty .ic {{ font-size:2.2rem; margin-bottom:.4rem; }}
.empty b {{ color:{NAVY} !important; font-size:1.05rem; }}

[data-testid="stExpander"] {{ background:{WHITE}; border:1px solid #D6E6F8; border-radius:12px; }}
[data-testid="stAlert"] {{ border-radius:12px; }}
.foot {{ text-align:center; color:#6F87A6 !important; font-size:.8rem; margin-top:2rem; }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Small HTML helpers
# --------------------------------------------------------------------------
def esc(value):
    return html.escape(str(value))


def metric_card(label, value, unit="", sub=""):
    unit_html = f"<small>{esc(unit)}</small>" if unit else ""
    sub_html = f'<div class="sub">{esc(sub)}</div>' if sub else ""
    return (
        f'<div class="mcard"><div class="lbl">{esc(label)}</div>'
        f'<div class="val">{esc(value)}{unit_html}</div>{sub_html}</div>'
    )


def section(number, title):
    st.markdown(
        f'<div class="sec"><div class="num">{number}</div><div class="ttl">{esc(title)}</div></div>',
        unsafe_allow_html=True,
    )


def chips(items):
    body = "".join(f'<span class="chip {kind}">{esc(text)}</span>' for text, kind in items)
    st.markdown(f'<div class="chips">{body}</div>', unsafe_allow_html=True)


def check_sequence(sequence):
    """Shape checks shared by the engine list and the uploader; returns an error or None."""
    if sequence.ndim not in (2, 3):
        return "Expected a 2D or 3D sequence."
    if sequence.shape[-2] != REQUIRED_STEPS:
        return f"Sequence must contain {REQUIRED_STEPS} time steps."
    if sequence.ndim == 3 and sequence.shape[0] != 1:
        return "Upload one sequence only."
    return None


@st.cache_data(show_spinner=False)
def load_demo_engines():
    """Demo engines from demo_inputs/: a raw window CSV plus its true RUL."""
    if not os.path.exists(DEMO_CATALOG):
        return []

    catalog = pd.read_csv(DEMO_CATALOG)
    engines = []
    for row in catalog.itertuples():
        path = os.path.join(DEMO_DIR, str(row.file))
        if not os.path.exists(path):
            continue
        engines.append(
            {
                "label": str(row.label),
                "kind": str(row.type),
                "true_rul": float(row.true_rul),
                "path": path,
                "source": str(row.source),
                "note": str(getattr(row, "note", "") or ""),
            }
        )
    return engines


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
architecture = str(CONFIG.get("architecture", "GRU")).upper()
selected_seed = CONFIG.get("selected_seed", "—")
n_features = len(USED_FEATURES) if USED_FEATURES else "—"

with st.sidebar:
    st.markdown(
        '<div class="sb-title">✈️ RUL Predictor</div>'
        '<div class="sb-sub">Neural Networks project (AIE231)<br>Alamein International University</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sb-h">Deployed model</div>', unsafe_allow_html=True)
    rows = [
        ("Architecture", architecture),
        ("Selected seed", selected_seed),
        ("Recurrent layers", CFG_INNER.get("n_layers", "—")),
        (
            "Units",
            f'{CFG_INNER.get("units_1", "—")} / {CFG_INNER.get("units_2", "—")}',
        ),
        ("Dropout", CFG_INNER.get("dropout", "—")),
        ("Optimizer", str(CFG_INNER.get("optimizer", "—")).upper()),
        ("Window", f"{REQUIRED_STEPS} cycles"),
        ("Features", n_features),
    ]
    st.markdown(
        "".join(
            f'<div class="sb-row"><span>{esc(k)}</span><span>{esc(v)}</span></div>'
            for k, v in rows
        ),
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sb-h">How to use</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sb-step">1. Pick a <b>test engine</b> from the list.</div>'
        '<div class="sb-step">2. The prediction and its true RUL appear at once.</div>'
        '<div class="sb-step">3. Or upload your own file instead.</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sb-h">Input format</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sb-step"><b>.csv</b>: raw cycles of one engine, scaled here '
        "with the saved scaler.</div>"
        f'<div class="sb-step"><b>.npy / .npz</b>: a prepared sequence, shape '
        f'<b>({REQUIRED_STEPS}, {n_features})</b>.</div>'
        '<div class="sb-step">A .npz may also carry <b>true_rul</b>.</div>',
        unsafe_allow_html=True,
    )

# --------------------------------------------------------------------------
# Hero + overview cards
# --------------------------------------------------------------------------
st.markdown(
    '<div class="hero"><span class="tag">Predictive maintenance</span>'
    "<h1>NASA C-MAPSS · Remaining Useful Life Prediction</h1>"
    "<p>Pick a turbofan engine and the deployed recurrent neural network estimates how many "
    "operating cycles it has left before failure, next to the true value recorded for it.</p></div>",
    unsafe_allow_html=True,
)

c1, c2, c3, c4 = st.columns(4)
c1.markdown(metric_card("Model", architecture, "", f"Seed {selected_seed} (selected on validation)"), unsafe_allow_html=True)
c2.markdown(metric_card("Input window", REQUIRED_STEPS, "time steps", "Consecutive engine cycles"), unsafe_allow_html=True)
c3.markdown(metric_card("Features", n_features, "per step", "Operating settings, sensors, cycle"), unsafe_allow_html=True)
c4.markdown(metric_card("Output", "RUL", "cycles", "Regression: cycles until failure"), unsafe_allow_html=True)

st.write("")

# --------------------------------------------------------------------------
# Upload + prediction (logic identical to the original app)
# --------------------------------------------------------------------------
left, right = st.columns([1.1, 1], gap="large")

sequence = None
valid = False
clicked = False

with left:
    section(1, "Choose an engine")
    demo_engines = load_demo_engines()
    labels = [engine["label"] for engine in demo_engines]

    st.markdown(
        f'<div class="hint">Three kinds of engine: one the model was trained on, test '
        f"engines it never saw, and one clear failure case. Their last {REQUIRED_STEPS} "
        "cycles are stored in the repository, so the demo needs no upload and no "
        "setup.</div>",
        unsafe_allow_html=True,
    )

    if demo_engines:
        choice = st.selectbox(
            "Test engine",
            ["Select an engine"] + labels,
            label_visibility="collapsed",
        )
    else:
        choice = "Select an engine"
        st.info("demo_inputs/ is missing, so there are no prepared engines to pick.")

    with st.expander("Or upload your own sequence", expanded=not demo_engines):
        uploaded_file = st.file_uploader(
            "Upload sequence file",
            type=["csv", "npy", "npz"],
            label_visibility="collapsed",
        )
        st.caption(
            "A raw .csv window (one engine, the project's columns) or a prepared "
            ".npy / .npz sequence."
        )

    true_rul = None
    true_rul_source = ""
    engine_id = None
    chosen = None

    if uploaded_file is not None:
        try:
            payload = uploaded_file.getvalue()
            suffix = uploaded_file.name.rsplit(".", 1)[-1].lower()

            if suffix == "csv":
                raw = pd.read_csv(io.BytesIO(payload))
                sequence = prepare_raw_window(raw)
                kind = "raw CSV, scaled here"
                if "id" in raw.columns and len(raw):
                    engine_id = int(raw["id"].iloc[0])
                if "RUL" in raw.columns:
                    true_rul = float(raw["RUL"].iloc[-1])
                    true_rul_source = "the RUL column of the uploaded file"

            elif suffix == "npz":
                bundle = np.load(io.BytesIO(payload), allow_pickle=False)
                keys = set(bundle.files)
                if "sequence" in keys:
                    sequence = bundle["sequence"]
                    kind = "prepared sequence"
                elif "raw_window" in keys:
                    sequence = prepare_raw_window(bundle["raw_window"])
                    kind = "raw window, scaled here"
                else:
                    raise ValueError(
                        "The .npz file needs a 'sequence' or a 'raw_window' array."
                    )
                if "true_rul" in keys:
                    true_rul = float(np.asarray(bundle["true_rul"]).ravel()[0])
                    true_rul_source = "the uploaded file"
                if "engine_id" in keys:
                    engine_id = int(np.asarray(bundle["engine_id"]).ravel()[0])

            else:
                sequence = np.load(io.BytesIO(payload), allow_pickle=False)
                kind = "prepared sequence"

            sequence = np.asarray(sequence)
            problem = check_sequence(sequence)

            if problem:
                st.error(problem)
            else:
                valid = True
                feat_ok = (not USED_FEATURES) or sequence.shape[-1] == len(ALL_FEATURES)
                items = [(f"File: {uploaded_file.name}", ""), (kind, "")]
                if engine_id is not None:
                    items.append((f"Engine {engine_id}", "ok"))
                items += [
                    (f"Shape {tuple(sequence.shape)}", "ok"),
                    (f"{sequence.shape[-2]} time steps", "ok"),
                    (f"{sequence.shape[-1]} features", "ok" if feat_ok else "bad"),
                ]
                chips(items)
                if not feat_ok:
                    st.warning(
                        f"The model was configured with {len(ALL_FEATURES)} features per step; "
                        f"this file has {sequence.shape[-1]}. Prediction may fail."
                    )
                clicked = st.button("Predict RUL", type="primary")

        except Exception as e:
            st.error(str(e))

    elif choice != "Select an engine":
        chosen = demo_engines[labels.index(choice)]
        try:
            raw_window = pd.read_csv(chosen["path"])
            sequence = np.asarray(prepare_raw_window(raw_window))
            problem = check_sequence(sequence)
            if problem:
                st.error(problem)
            else:
                valid = True
                clicked = True
                true_rul = chosen["true_rul"]
                true_rul_source = chosen["source"]
                if "id" in raw_window.columns and len(raw_window):
                    engine_id = int(raw_window["id"].iloc[0])
                chips(
                    [
                        (chosen["kind"], "ok"),
                        (f"Last {REQUIRED_STEPS} raw cycles", ""),
                        (f"Shape {tuple(sequence.shape)}", "ok"),
                        ("Scaled with the saved scaler", "ok"),
                    ]
                )
                if chosen["note"]:
                    st.caption(chosen["note"])
        except Exception as e:
            st.error(str(e))

with right:
    section(2, "Prediction result")
    if clicked:
        try:
            with st.spinner("Running the model..."):
                prediction = predict_rul_from_sequence(sequence)
            rul_value = float(prediction[0])
            fill = max(0.0, min(rul_value / RUL_SCALE, 1.0)) * 100
            st.markdown(
                '<div class="result"><div class="lbl">Predicted remaining useful life</div>'
                f'<div class="big">{rul_value:.2f}<small>cycles</small></div>'
                f'<div class="bar"><div style="width:{fill:.1f}%"></div></div>'
                f'<div class="bar-lbl"><span>0</span><span>{RUL_SCALE:.0f}-cycle training scale</span></div>'
                '<div class="note">Estimated operating cycles left before failure. '
                "Over-estimating life is the costlier error, so treat high values with care.</div></div>",
                unsafe_allow_html=True,
            )
            st.success(f"Predicted RUL: {rul_value:.2f} cycles")

            st.write("")
            if true_rul is None:
                st.markdown(
                    metric_card(
                        "Actual RUL",
                        "\u2014",
                        "",
                        "Not available: this input carries no true RUL",
                    ),
                    unsafe_allow_html=True,
                )
            else:
                error = rul_value - true_rul
                if abs(error) <= 5:
                    verdict = "Close: within \u00b15 cycles"
                elif error > 0:
                    verdict = "Over-estimates life (late)"
                else:
                    verdict = "Under-estimates life (early)"
                engine_note = f" \u00b7 engine {engine_id}" if engine_id is not None else ""
                g1, g2 = st.columns(2)
                g1.markdown(
                    metric_card(
                        "Actual RUL",
                        f"{true_rul:.2f}",
                        "cycles",
                        f"Ground truth{engine_note}",
                    ),
                    unsafe_allow_html=True,
                )
                g2.markdown(
                    metric_card(
                        "Error (predicted - actual)",
                        f"{error:+.2f}",
                        "cycles",
                        verdict,
                    ),
                    unsafe_allow_html=True,
                )
                st.caption(
                    f"Actual RUL source: {true_rul_source or 'provided in the uploaded file'}."
                )
        except Exception as e:
            st.error(str(e))
    else:
        hint = (
            "Click <b>Predict RUL</b> to run the model."
            if valid
            else "Pick a test engine above, or upload a file, to enable prediction."
        )
        st.markdown(
            f'<div class="empty"><div class="ic">📈</div><b>Awaiting input</b><div>{hint}</div></div>',
            unsafe_allow_html=True,
        )

# --------------------------------------------------------------------------
# Uploaded data preview
# --------------------------------------------------------------------------
if valid:
    st.write("")
    with st.expander("Preview uploaded sequence", expanded=False):
        flat = np.asarray(sequence).reshape(REQUIRED_STEPS, -1)
        if ALL_FEATURES and flat.shape[1] == len(ALL_FEATURES):
            columns = ALL_FEATURES
        else:
            columns = [f"feature_{i}" for i in range(flat.shape[1])]
        preview = pd.DataFrame(flat, columns=columns)
        preview.index = np.arange(1, REQUIRED_STEPS + 1)
        preview.index.name = "time step"
        st.caption("Values as uploaded (already preprocessed / scaled).")
        st.line_chart(preview)
        st.dataframe(preview)

# --------------------------------------------------------------------------
# Recorded evaluation (static, from README)
# --------------------------------------------------------------------------
st.write("")
section(3, "Recorded model evaluation")
st.markdown(
    '<div class="hint">Final GRU (seed 2026), evaluation run recorded in the project README '
    "(section 5.3, Member 6). These are documented values, not computed by this app.</div>",
    unsafe_allow_html=True,
)
m_cols = st.columns(len(RECORDED_METRICS))
for col, (name, value, unit, sub) in zip(m_cols, RECORDED_METRICS):
    col.markdown(metric_card(name, value, unit, sub), unsafe_allow_html=True)

st.markdown(
    '<div class="foot">NASA C-MAPSS FD001 · Neural Networks course project (AIE231) · '
    "Alamein International University</div>",
    unsafe_allow_html=True,
)
