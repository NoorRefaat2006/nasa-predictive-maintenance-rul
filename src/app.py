import html
import io

import numpy as np
import streamlit as st

import predict
from predict import predict_rul_from_sequence

REQUIRED_TIME_STEPS = 30

st.set_page_config(
    page_title="NASA C-MAPSS | Predictive Maintenance",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], [data-testid="stAppViewContainer"] {
    font-family: 'Inter', 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
}
[data-testid="stAppViewContainer"] {
    background: #F3F6FB;
}
[data-testid="stHeader"] {
    background: transparent;
}
footer {
    visibility: hidden;
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1280px;
}

/* ---------- Header ---------- */
.nasa-header {
    background: linear-gradient(135deg, #0B1F3A 0%, #13315C 55%, #1F5A99 100%);
    border-radius: 18px;
    padding: 28px 34px;
    color: #FFFFFF;
    box-shadow: 0 10px 30px rgba(11, 31, 58, 0.25);
    margin-bottom: 14px;
}
.nasa-eyebrow {
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #9CC9F5;
    margin-bottom: 6px;
}
.nasa-title {
    font-size: 30px;
    font-weight: 800;
    line-height: 1.2;
    margin: 0;
    color: #FFFFFF;
}
.nasa-subtitle {
    font-size: 15px;
    line-height: 1.6;
    color: #D6E6F7;
    margin: 10px 0 0 0;
    max-width: 780px;
}

/* ---------- KPI cards ---------- */
.kpi {
    background: #FFFFFF;
    border: 1px solid #E3EAF4;
    border-radius: 16px;
    padding: 20px 22px;
    box-shadow: 0 4px 14px rgba(11, 31, 58, 0.06);
    min-height: 150px;
    position: relative;
    overflow: hidden;
    margin-bottom: 8px;
}
.kpi::before {
    content: "";
    position: absolute;
    left: 0;
    top: 0;
    bottom: 0;
    width: 5px;
    background: var(--accent, #2E86DE);
}
.kpi-label {
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #5B6B82;
    margin-bottom: 8px;
}
.kpi-value {
    font-size: 28px;
    font-weight: 700;
    color: #0B1F3A;
    line-height: 1.2;
}
.kpi-hero-value {
    font-size: 56px;
    font-weight: 800;
    color: #0B1F3A;
    line-height: 1.05;
    letter-spacing: -0.02em;
}
.kpi-unit {
    font-size: 18px;
    font-weight: 600;
    color: #2E86DE;
    margin-left: 6px;
}
.kpi-sub {
    font-size: 13px;
    color: #6B7A90;
    margin-top: 10px;
    line-height: 1.5;
}
.kpi-row {
    font-size: 13px;
    color: #3B4A60;
    padding: 5px 0;
    border-bottom: 1px dashed #E3EAF4;
    display: flex;
    justify-content: space-between;
    gap: 12px;
}
.kpi-row:last-child {
    border-bottom: none;
}
.kpi-row span:last-child {
    font-weight: 600;
    color: #0B1F3A;
    text-align: right;
}

/* ---------- Badges & alerts ---------- */
.badge {
    display: inline-block;
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    margin-bottom: 4px;
}
.badge-ok    { background: #E6F7EE; color: #15803D; }
.badge-warn  { background: #FEF3C7; color: #92400E; }
.badge-err   { background: #FDE8E8; color: #B91C1C; }
.badge-idle  { background: #E8EEF7; color: #3B5573; }

.alert {
    border-radius: 12px;
    padding: 12px 16px;
    font-size: 14px;
    line-height: 1.5;
    margin: 12px 0;
    border-left: 4px solid;
}
.alert-ok   { background: #ECFDF3; border-color: #16A34A; color: #14532D; }
.alert-err  { background: #FEF2F2; border-color: #DC2626; color: #7F1D1D; }
.alert-info { background: #EEF6FF; border-color: #2E86DE; color: #1E3A5F; }

/* ---------- Section titles ---------- */
.section-title {
    font-size: 18px;
    font-weight: 700;
    color: #0B1F3A;
    margin: 0 0 4px 0;
}
.section-sub {
    font-size: 13px;
    color: #6B7A90;
    margin: 0 0 14px 0;
    line-height: 1.5;
}

/* ---------- Upload area ---------- */
[data-testid="stFileUploader"] section {
    border: 2px dashed #7FB3E6;
    background: #F5F9FF;
    border-radius: 14px;
    transition: all 0.2s ease;
}
[data-testid="stFileUploader"] section:hover {
    border-color: #2E86DE;
    background: #EAF3FF;
}

/* ---------- Buttons ---------- */
.stButton > button {
    background: linear-gradient(135deg, #0B1F3A 0%, #1F5A99 100%);
    color: #FFFFFF;
    border: none;
    border-radius: 10px;
    padding: 0.65rem 1.4rem;
    font-weight: 600;
    font-size: 15px;
    width: 100%;
    box-shadow: 0 4px 12px rgba(11, 31, 58, 0.2);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.stButton > button:hover {
    color: #FFFFFF;
    transform: translateY(-1px);
    box-shadow: 0 8px 18px rgba(11, 31, 58, 0.28);
}
.stButton > button:focus:not(:active) {
    color: #FFFFFF;
    border: none;
}

/* ---------- How it works ---------- */
.step {
    display: flex;
    gap: 14px;
    align-items: flex-start;
    margin-bottom: 14px;
}
.step-num {
    flex: 0 0 32px;
    height: 32px;
    border-radius: 50%;
    background: #DCEBFA;
    color: #0B1F3A;
    font-weight: 700;
    font-size: 14px;
    display: flex;
    align-items: center;
    justify-content: center;
}
.step-title {
    font-size: 14px;
    font-weight: 700;
    color: #0B1F3A;
    margin-bottom: 2px;
}
.step-text {
    font-size: 13px;
    color: #5B6B82;
    line-height: 1.5;
}

.footer-note {
    text-align: center;
    font-size: 12px;
    color: #8A97AB;
    margin-top: 28px;
}

/* ---------- Responsive ---------- */
@media (max-width: 768px) {
    .nasa-header { padding: 20px; }
    .nasa-title { font-size: 22px; }
    .kpi-hero-value { font-size: 42px; }
    .kpi { min-height: auto; }
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def kpi_card(label, value_html, sub_html="", accent="#2E86DE", extra_html=""):
    return f"""
    <div class="kpi" style="--accent: {accent};">
        <div class="kpi-label">{label}</div>
        {value_html}
        {extra_html}
        <div class="kpi-sub">{sub_html}</div>
    </div>
    """


def badge(text, kind):
    return f'<span class="badge badge-{kind}">{html.escape(text)}</span>'


def alert(text, kind):
    return f'<div class="alert alert-{kind}">{html.escape(text)}</div>'


def validate_sequence(sequence):
    """Same checks, in the same order, as the original app."""
    if sequence.ndim not in (2, 3):
        return "Expected a 2D or 3D sequence."
    if sequence.shape[-2] != REQUIRED_TIME_STEPS:
        return "Sequence must contain 30 time steps."
    if sequence.ndim == 3 and sequence.shape[0] != 1:
        return "Upload one sequence only."
    return None


def model_summary():
    """Read-only information from the already-loaded model and config."""
    cfg = predict.config
    model_cfg = cfg.get("configuration", {})
    try:
        params = f"{predict.model.count_params():,}"
    except Exception:
        params = "—"
    return {
        "architecture": str(cfg.get("architecture", "model")).upper(),
        "layers": model_cfg.get("n_layers", "—"),
        "units": f"{model_cfg.get('units_1', '—')} / {model_cfg.get('units_2', '—')}",
        "window": model_cfg.get("window", REQUIRED_TIME_STEPS),
        "features": len(cfg.get("features_used", [])),
        "rul_scale": cfg.get("RUL_SCALE", "—"),
        "params": params,
    }


if "prediction" not in st.session_state:
    st.session_state.prediction = None

info = model_summary()

# ---------- Header ----------
st.markdown(
    """
    <div class="nasa-header">
        <div class="nasa-eyebrow">AI Predictive Maintenance Dashboard</div>
        <h1 class="nasa-title">NASA C-MAPSS | Predictive Maintenance System</h1>
        <p class="nasa-subtitle">
            Estimates how many operating cycles a turbofan engine has left before
            failure, using a deep learning model trained on 30-cycle sensor windows
            from the NASA C-MAPSS dataset.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Reserve the top card row; it is filled after the upload is processed.
card_cols = st.columns([1.4, 1, 1], gap="medium")

# ---------- Upload + How it works ----------
left, right = st.columns([3, 2], gap="large")

sequence = None
input_status = "awaiting"  # awaiting | valid | invalid
input_message = ""
uploaded_file = None
prediction_error = None

with left:
    with st.container(border=True):
        st.markdown(
            '<div class="section-title">Upload Engine Sequence</div>'
            '<div class="section-sub">Drag and drop one preprocessed <b>.npy</b> file '
            'containing a single sequence with <b>30 time steps</b>.</div>',
            unsafe_allow_html=True,
        )

        uploaded_file = st.file_uploader(
            "Upload NPY file",
            type=["npy"],
            label_visibility="collapsed",
        )

        if uploaded_file is not None:
            try:
                sequence = np.load(
                    io.BytesIO(uploaded_file.getvalue()),
                    allow_pickle=False,
                )
                error = validate_sequence(sequence)
                if error:
                    input_status = "invalid"
                    input_message = error
                    sequence = None
                else:
                    input_status = "valid"
            except Exception as e:
                input_status = "invalid"
                input_message = str(e)
                sequence = None

        if input_status == "invalid":
            st.markdown(alert(input_message, "err"), unsafe_allow_html=True)
        elif input_status == "valid":
            st.markdown(
                alert("Sequence validated. Ready for prediction.", "ok"),
                unsafe_allow_html=True,
            )
            if st.button("Predict RUL"):
                try:
                    prediction = predict_rul_from_sequence(sequence)
                    st.session_state.prediction = {
                        "file": uploaded_file.name,
                        "value": float(prediction[0]),
                    }
                except Exception as e:
                    st.session_state.prediction = None
                    prediction_error = str(e)
        else:
            st.markdown(
                alert("Upload a .npy file to begin.", "info"),
                unsafe_allow_html=True,
            )

        if prediction_error:
            st.markdown(alert(prediction_error, "err"), unsafe_allow_html=True)

with right:
    with st.container(border=True):
        st.markdown(
            '<div class="section-title">How It Works</div>'
            '<div class="section-sub">From raw sequence to remaining life estimate.</div>',
            unsafe_allow_html=True,
        )
        steps = [
            (
                "Upload the sequence",
                "A preprocessed .npy array with 30 consecutive engine cycles.",
            ),
            (
                "Validate the shape",
                "The app checks dimensions and confirms exactly 30 time steps.",
            ),
            (
                "Select features",
                f"The {info['features']} sensor and operating features the model was trained on are kept.",
            ),
            (
                "Run the neural network",
                f"A {html.escape(info['architecture'])} network estimates normalised RUL.",
            ),
            (
                "Rescale to cycles",
                f"The output is multiplied by the RUL scale ({html.escape(str(info['rul_scale']))}) to give cycles.",
            ),
        ]
        steps_html = "".join(
            f"""
            <div class="step">
                <div class="step-num">{i}</div>
                <div>
                    <div class="step-title">{title}</div>
                    <div class="step-text">{text}</div>
                </div>
            </div>
            """
            for i, (title, text) in enumerate(steps, start=1)
        )
        st.markdown(steps_html, unsafe_allow_html=True)

# ---------- Dashboard cards ----------
pred = st.session_state.prediction
has_current_prediction = (
    pred is not None
    and uploaded_file is not None
    and input_status == "valid"
    and pred["file"] == uploaded_file.name
)

with card_cols[0]:
    if has_current_prediction:
        rul_value = f"{pred['value']:.2f}"
        value_html = (
            f'<div><span class="kpi-hero-value">{rul_value}</span>'
            f'<span class="kpi-unit">cycles</span></div>'
        )
        sub = "Estimated number of operating cycles remaining before failure."
        badge_html = badge("Prediction complete", "ok")
    else:
        value_html = (
            '<div><span class="kpi-hero-value" style="color:#9AA8BC;">—</span>'
            '<span class="kpi-unit" style="color:#9AA8BC;">cycles</span></div>'
        )
        sub = "Upload a sequence and click Predict RUL to see the estimate."
        badge_html = badge("Awaiting prediction", "idle")
    st.markdown(
        kpi_card(
            "Predicted Remaining Useful Life (RUL)",
            value_html,
            sub,
            accent="#0B1F3A",
            extra_html=f"<div style='margin-top:10px'>{badge_html}</div>",
        ),
        unsafe_allow_html=True,
    )

with card_cols[1]:
    st.markdown(
        kpi_card(
            "Model Status",
            f'<div class="kpi-value">Loaded and ready</div>'
            f'<div style="margin-top:8px">{badge("Online", "ok")}</div>',
            "",
            accent="#2E86DE",
            extra_html=f"""
                <div style="margin-top:12px">
                    <div class="kpi-row"><span>Architecture</span><span>{html.escape(info['architecture'])}</span></div>
                    <div class="kpi-row"><span>Layers</span><span>{html.escape(str(info['layers']))}</span></div>
                    <div class="kpi-row"><span>Units</span><span>{html.escape(info['units'])}</span></div>
                    <div class="kpi-row"><span>Parameters</span><span>{html.escape(info['params'])}</span></div>
                </div>
            """,
        ),
        unsafe_allow_html=True,
    )

with card_cols[2]:
    if input_status == "valid" and sequence is not None:
        shape_text = html.escape(str(sequence.shape))
        status_html = badge("Valid input", "ok")
        rows = f"""
            <div class="kpi-row"><span>Shape</span><span>{shape_text}</span></div>
            <div class="kpi-row"><span>Time steps</span><span>{sequence.shape[-2]}</span></div>
            <div class="kpi-row"><span>Features in file</span><span>{sequence.shape[-1]}</span></div>
            <div class="kpi-row"><span>Data type</span><span>{html.escape(str(sequence.dtype))}</span></div>
            <div class="kpi-row"><span>Model features</span><span>{info['features']}</span></div>
        """
        sub = ""
    elif input_status == "invalid":
        status_html = badge("Invalid input", "err")
        rows = ""
        sub = html.escape(input_message)
    else:
        status_html = badge("No input", "idle")
        rows = f"""
            <div class="kpi-row"><span>Required time steps</span><span>{REQUIRED_TIME_STEPS}</span></div>
            <div class="kpi-row"><span>Model features</span><span>{info['features']}</span></div>
            <div class="kpi-row"><span>Accepted format</span><span>.npy</span></div>
        """
        sub = ""
    st.markdown(
        kpi_card(
            "Input Sequence Information",
            f'<div style="margin-bottom:6px">{status_html}</div>',
            sub,
            accent="#7FB3E6",
            extra_html=f'<div style="margin-top:8px">{rows}</div>',
        ),
        unsafe_allow_html=True,
    )

st.markdown(
    '<div class="footer-note">NASA C-MAPSS FD001 turbofan engine degradation dataset '
    '· Neural Networks project · Alamein International University</div>',
    unsafe_allow_html=True,
)
