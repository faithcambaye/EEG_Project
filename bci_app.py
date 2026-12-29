"""Left or Right? Motor imagery EEG decoder (offline replay, not a medical tool)."""
import time

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from mne.datasets import eegbci
from mne.decoding import CSP
from plotly.subplots import make_subplots
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from scipy.signal import butter, sosfilt, sosfilt_zi, welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.pipeline import make_pipeline

RUNS = [4, 8, 12]                 # imagined left or right fist
PRE, START, STOP = 1.0, 0.5, 3.5  # s: pre-cue context, decode window after cue
PIPELINES = ["CSP + LDA", "Tangent space + LR"]
BLUE, AMBER = "#4cc9f0", "#ffb454"

st.set_page_config(page_title="Left or Right? EEG Decoder", layout="wide")
st.markdown("""<style>
h1,h2,h3{letter-spacing:-.02em}
[data-testid="stMetric"]{border:1px solid #2a3a55;border-radius:8px;padding:12px 16px;background:#101a2e}
.stButton>button{border:1px solid #4cc9f0;border-radius:6px;font-weight:600}
.bar{display:flex;height:42px;border-radius:6px;overflow:hidden;font-weight:700;color:#08101f}
.bar div{display:flex;align-items:center;justify-content:center;white-space:nowrap;transition:width .4s}
@media (prefers-reduced-motion:reduce){.bar div{transition:none}}
</style>""", unsafe_allow_html=True)


# ---------- Data and signal processing ----------
@st.cache_resource(show_spinner="Loading brain recordings...")
def load(person):
    """Unfiltered epochs per run. TODO: swap in your own loader here.
    Return [(X[trials, channels, samples] in volts, y[0=left, 1=right]), ...], info.
    Each epoch must span -PRE to STOP seconds around the cue."""
    runs = []
    for path in eegbci.load_data(person, RUNS, update_path=True):
        raw = mne.io.read_raw_edf(path, preload=True, verbose=False)
        eegbci.standardize(raw)
        raw.set_montage("standard_1005")
        events, _ = mne.events_from_annotations(raw, event_id={"T1": 0, "T2": 1}, verbose=False)
        ep = mne.Epochs(raw, events, tmin=-PRE, tmax=STOP, baseline=None,
                        preload=True, verbose=False)
        runs.append((ep.get_data().astype(np.float64), ep.events[:, 2]))
    return runs, raw.info


def bandpass(x, fs):
    """Causal 8-30 Hz Butterworth: uses past samples only, as a live system must."""
    sos = butter(4, [8, 30], btype="bandpass", fs=fs, output="sos")
    zi = sosfilt_zi(sos).reshape((len(sos),) + (1,) * (x.ndim - 1) + (2,))
    return sosfilt(sos, x, axis=-1, zi=zi * x[None, ..., :1])[0]


def preprocess(x, fs):
    """Filter from the pre-cue context onward, then crop to the imagery window."""
    return bandpass(x, fs)[..., int((PRE + START) * fs):]


def build(name):
    if name == PIPELINES[0]:
        return make_pipeline(CSP(n_components=4, reg="ledoit_wolf", log=True),
                             LinearDiscriminantAnalysis())
    return make_pipeline(Covariances("lwf"), TangentSpace(metric="riemann"),
                         LogisticRegression(max_iter=1000))


@st.cache_resource(show_spinner="Cross-validating the decoder...")
def evaluate(person, name):
    """Leave one run out: each model is tested on a run it never saw."""
    runs, info = load(person)
    models, preds, aucs = [], [], []
    for i, (x_te, y_te) in enumerate(runs):
        x_tr = np.concatenate([r[0] for j, r in enumerate(runs) if j != i])
        y_tr = np.concatenate([r[1] for j, r in enumerate(runs) if j != i])
        model = build(name).fit(preprocess(x_tr, info["sfreq"]), y_tr)
        proba = model.predict_proba(preprocess(x_te, info["sfreq"]))[:, 1]
        models.append(model)
        preds.append((proba >= 0.5).astype(int))
        aucs.append(roc_auc_score(y_te, proba))
    y = np.concatenate([r[1] for r in runs])
    pred = np.concatenate(preds)
    return models, np.mean(y == pred), np.mean(aucs), confusion_matrix(y, pred, labels=[0, 1])


def decode(model, epoch, seconds, fs):
    """Return P(right), preprocessing ms and inference ms using data up to `seconds`."""
    chunk = epoch[None, :, :int((PRE + START + seconds) * fs)]
    t0 = time.perf_counter()
    window = preprocess(chunk, fs)
    t1 = time.perf_counter()
    p = float(model.predict_proba(window)[0, 1])
    return p, (t1 - t0) * 1000, (time.perf_counter() - t1) * 1000


# ---------- Plot helpers ----------
def style(fig, height):
    fig.update_layout(template="plotly_dark", height=height, margin=dict(l=10, r=10, t=30, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def bar(p):
    return (f'<div class="bar"><div style="width:{(1-p)*100:.1f}%;background:{AMBER}">'
            f'{"Left " + format(1-p, ".0%") if p < .88 else ""}</div>'
            f'<div style="width:{p*100:.1f}%;background:{BLUE}">'
            f'{"Right " + format(p, ".0%") if p > .12 else ""}</div></div>')


def topomap(values, info, titles, cmap):
    fig, axes = plt.subplots(1, len(values), figsize=(3 * len(values), 3), squeeze=False)
    fig.patch.set_facecolor("white")
    for ax, v, title in zip(axes[0], values, titles):
        mne.viz.plot_topomap(v, info, axes=ax, cmap=cmap, show=False)
        ax.set_title(title, fontsize=9)
    st.pyplot(fig, width="content")
    plt.close(fig)


# ---------- Sidebar ----------
with st.sidebar:
    st.header("Session")
    person = int(st.number_input("Subject ID", 1, 20, 1))
    test_run = st.selectbox("Recording to test on", [0, 1, 2], format_func=lambda i: f"Run {RUNS[i]}")
    name = st.selectbox("Decoder pipeline", PIPELINES)
    if st.button("Reset scoreboard"):
        st.session_state.history = {}

try:
    runs, info = load(person)
    models, acc, auc, cm = evaluate(person, name)
except Exception as error:
    st.error(f"Could not load or decode the recordings: {error}")
    st.stop()

fs, names = info["sfreq"], info["ch_names"]
x_test, y_test = runs[test_run]
model = models[test_run]
history = st.session_state.setdefault("history", {})

# ---------- Game ----------
st.title("Left or right?")
st.write("Someone imagined squeezing a fist. Can you, or a model, tell which hand from their EEG?")
game, score = st.columns([2, 1], gap="large")

with game:
    trial = st.slider("Trial", 1, len(y_test), 1) - 1
    key = (person, test_run, trial)
    guess = st.radio("Your guess first", ["Left", "Right"], horizontal=True, index=None,
                     key=f"guess{key}", help="Each hand is mostly controlled by the opposite side of the "
                     "brain. Imagining a right-hand movement tends to weaken the 8-12 Hz mu rhythm "
                     "over the left motor cortex (near C3). This is event-related desynchronization.")
    st.caption("Stuck? The band power tab below holds clues. The effect is often faint in one trial.")
    play = st.button("Play trial", type="primary")
    slot, note = st.empty(), st.empty()
    slot.markdown(bar(0.5), unsafe_allow_html=True)
    if play:
        for seconds in (1.0, 1.5, 2.0, 2.5, 3.0):
            p, pre_ms, inf_ms = decode(model, x_test[trial], seconds, fs)
            slot.markdown(bar(p), unsafe_allow_html=True)
            note.caption(f"Listening: {seconds:.1f} s of imagery")
            time.sleep(0.5)
        answer = ["Left", "Right"][y_test[trial]]
        decoded = ["Left", "Right"][int(p >= 0.5)]
        note.markdown(f"Model says **{decoded}**. Actual: **{answer}**."
                      + (f" You said **{guess}**." if guess else ""))
        # Only the first reveal of a trial counts, so replays cannot inflate the score
        history.setdefault(key, (None if guess is None else guess == answer, decoded == answer))
    st.caption("Bar shows the model's probability estimate, which is not calibrated certainty.")

with score:
    st.subheader("Session score")
    a, b = st.columns(2)
    you = [h[0] for h in history.values() if h[0] is not None]
    bot = [h[1] for h in history.values()]
    a.metric("You", f"{np.mean(you):.0%}" if you else "-", f"{len(you)} guesses", delta_color="off")
    b.metric("Model", f"{np.mean(bot):.0%}" if bot else "-", f"{len(bot)} trials", delta_color="off")
    if bot:
        fig = go.Figure()
        for label, vals, color in (("You", you, AMBER), ("Model", bot, BLUE)):
            if vals:
                fig.add_scatter(y=np.cumsum(vals) / np.arange(1, len(vals) + 1), name=label,
                                mode="lines+markers", line_color=color)
        fig.update_yaxes(range=[0, 1.05], tickformat=".0%")
        st.plotly_chart(style(fig, 220))

# ---------- Performance and telemetry ----------
st.subheader("Decoder performance")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Cross-validated accuracy", f"{acc:.0%}", help="Leave one run out. Chance is about 50%.")
m2.metric("Mean ROC-AUC", f"{auc:.2f}", help="Averaged over the three held-out runs.")
timing = np.array([decode(model, x_test[trial], 3.0, fs)[1:] for _ in range(30)])
m3.metric("Preprocessing, median", f"{np.median(timing[:, 0]):.2f} ms")
m4.metric("Inference, median", f"{np.median(timing[:, 1]):.2f} ms")
st.caption("Compute time over 30 repeats. Excludes the 3 s signal window, filter delay, "
           "acquisition and screen rendering.")

left, right = st.columns(2)
with left:
    heat = go.Figure(go.Heatmap(z=cm, x=["Left", "Right"], y=["Left", "Right"], text=cm,
                                texttemplate="%{text}", colorscale="Blues", showscale=False))
    heat.update_layout(xaxis_title="Predicted", yaxis_title="Actual", yaxis_autorange="reversed")
    st.plotly_chart(style(heat, 260))
with right:
    if st.toggle("Compare both pipelines"):
        rows = [(n, *evaluate(person, n)[1:3]) for n in PIPELINES]
        st.dataframe(pd.DataFrame(rows, columns=["Pipeline", "Accuracy", "ROC-AUC"]).round(2),
                     hide_index=True)
        st.caption("With about 45 trials, small gaps are noise. Picking the winner here and "
                   "quoting its score would be optimistic.")

# ---------- Inspector ----------
st.subheader("Engineering and signal processing inspector")
tab1, tab2, tab3 = st.tabs(["Raw vs. filtered", "Band power", "Spatial view"])
epoch = x_test[trial]
filtered = bandpass(epoch, fs)
t = np.arange(epoch.shape[-1]) / fs - PRE
motor = ["C3", "Cz", "C4"]

with tab1:
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, subplot_titles=motor)
    for row, ch in enumerate(motor, 1):
        i = names.index(ch)
        for label, sig, color in (("Raw", epoch[i] - epoch[i].mean(), "#8290a8"),
                                  ("8-30 Hz", filtered[i], BLUE)):
            fig.add_scatter(x=t, y=sig * 1e6, name=label, line=dict(color=color, width=1),
                            legendgroup=label, showlegend=row == 1, row=row, col=1)
    fig.add_vline(x=0, line_dash="dash")
    fig.add_vrect(x0=START, x1=STOP, opacity=0.08, fillcolor=BLUE, line_width=0)
    fig.update_xaxes(title_text="Seconds from cue", row=3, col=1)
    fig.update_yaxes(title_text="µV")
    st.plotly_chart(style(fig, 560))

with tab2:
    def psd(x):
        rest = welch(x[..., :int(PRE * fs)], fs, nperseg=int(fs))[1]
        f, task = welch(x[..., int((PRE + START) * fs):], fs, nperseg=int(fs))
        return f, rest, task

    idx = [names.index("C3"), names.index("C4")]
    f, rest, task = psd(epoch[idx])
    fig = go.Figure()
    for k, (ch, color) in enumerate((("C3 (left side)", AMBER), ("C4 (right side)", BLUE))):
        fig.add_scatter(x=f, y=task[k] * 1e12, name=ch, line_color=color)
    fig.add_vrect(x0=8, x1=12, opacity=0.15, annotation_text="Mu", line_width=0)
    fig.add_vrect(x0=13, x1=30, opacity=0.07, annotation_text="Beta", line_width=0)
    fig.update_xaxes(range=[2, 40], title_text="Hz")
    fig.update_yaxes(type="log", title_text="µV²/Hz")
    st.plotly_chart(style(fig, 340))

    _, r_all, t_all = psd(np.concatenate([r[0] for r in runs])[:, idx])
    y_all = np.concatenate([r[1] for r in runs])
    rows = []
    for band, lo, hi in (("Mu", 8, 12), ("Beta", 13, 30)):
        m = (f >= lo) & (f <= hi)
        change = lambda r, k: f"{(k[..., m].mean() / r[..., m].mean() - 1) * 100:+.0f}%"
        for k, ch in enumerate(("C3", "C4")):
            rows.append((band, ch, change(rest[k], task[k]),
                         *[change(r_all[y_all == c, k], t_all[y_all == c, k]) for c in (0, 1)]))
    st.dataframe(pd.DataFrame(rows, columns=["Band", "Channel", "This trial", "All left trials",
                                             "All right trials"]), hide_index=True)
    st.caption("Change from the 1 s before the cue; negative means power dropped (ERD). Textbook "
               "pattern: right imagery lowers C3, left lowers C4. Not every subject shows it.")

with tab3:
    # Occlusion: halve one electrode at a time and measure the decision score change
    window = preprocess(epoch, fs)
    batch = np.repeat(window[None], len(names) + 1, axis=0)
    for i in range(len(names)):
        batch[i + 1, i] *= 0.5
    scores = model.decision_function(batch)
    st.write("Electrodes the decision for this trial is most sensitive to:")
    topomap([np.abs(scores[1:] - scores[0])], info, ["Score change"], "viridis")
    top = np.argsort(np.abs(scores[1:] - scores[0]))[::-1][:5]
    st.caption("Top five: " + ", ".join(names[i] for i in top) + ". This shows model "
               "sensitivity, not where in the brain the signal began.")
    if name == PIPELINES[0]:
        st.write("CSP spatial patterns learned from the two training runs (sign is arbitrary):")
        topomap(model[0].patterns_[:4], info, [f"Pattern {i}" for i in range(1, 5)], "RdBu_r")
