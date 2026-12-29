import time

import mne
import numpy as np
import streamlit as st
from mne.datasets import eegbci
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline

RUNS = [4, 8, 12]  # imagined left or right fist

st.set_page_config(page_title="Left or Right? EEG Decoder", layout="centered")


@st.cache_resource(show_spinner="Loading brain recordings...")
def load(person):
    """Return one (signals, answers) pair per run, plus channel names and sampling rate."""
    runs = []
    for path in eegbci.load_data(person, RUNS, update_path=True):
        raw = mne.io.read_raw_edf(path, preload=True, verbose=False)
        eegbci.standardize(raw)
        raw.filter(7, 30, verbose=False)
        events, _ = mne.events_from_annotations(raw, event_id={"T1": 0, "T2": 1},
                                                verbose=False)
        epochs = mne.Epochs(raw, events, tmin=0.5, tmax=3.5, baseline=None,
                            preload=True, verbose=False)
        runs.append((epochs.get_data().astype(np.float64), epochs.events[:, 2]))
    return runs, raw.ch_names, raw.info["sfreq"]


@st.cache_resource(show_spinner="Training the decoder...")
def train(person, test_run):
    """Train on two runs and keep the third one hidden for testing."""
    runs, _, _ = load(person)
    x = np.concatenate([r[0] for i, r in enumerate(runs) if i != test_run])
    y = np.concatenate([r[1] for i, r in enumerate(runs) if i != test_run])
    model = make_pipeline(CSP(n_components=4, reg="ledoit_wolf", log=True),
                          LinearDiscriminantAnalysis())
    return model.fit(x, y)


def track(p_right, text):
    """Draw the dot: far left means surely left, far right means surely right."""
    return (f'<div style="display:flex;justify-content:space-between"><b>LEFT</b>'
            f'<b>RIGHT</b></div><div style="position:relative;height:44px;'
            f'border:1px solid #888;border-radius:22px">'
            f'<div style="position:absolute;top:6px;left:calc({p_right * 100:.0f}% - '
            f'{p_right * 30 + 1:.0f}px);width:30px;height:30px;border-radius:50%;'
            f'background:#2fb4ff;transition:left .4s"></div></div><p>{text}</p>')


st.title("Left or right?")
st.caption("Someone imagined squeezing a fist. Can a model tell which hand from their EEG? "
           "This replays recorded data. It is a learning project, not a medical tool.")

person = st.sidebar.number_input("Person", 1, 20, 1)
test_run = st.sidebar.selectbox("Recording to test on", [0, 1, 2],
                                format_func=lambda i: f"Run {RUNS[i]}")

try:
    runs, names, rate = load(int(person))
except Exception as error:
    st.error(f"Could not load the recordings: {error}")
    st.stop()

model = train(int(person), test_run)
x_test, y_test = runs[test_run]

accuracy = np.mean(model.predict(x_test) == y_test)
st.metric(f"Correct on the hidden recording ({len(y_test)} trials)", f"{accuracy:.0%}")
st.caption("Random guessing averages about 50%. With this few trials, "
           "scores can swing a lot by chance.")

trial = st.slider("Trial", 1, len(y_test), 1) - 1
guess = st.radio("Your guess first", ["Left", "Right"], horizontal=True, index=None)

slot = st.empty()
slot.markdown(track(0.5, "Press Play to decode this trial."), unsafe_allow_html=True)

if st.button("Play", type="primary"):
    signal = x_test[trial]
    for seconds in (1.0, 1.5, 2.0, 2.5, 3.0):
        window = signal[None, :, :int(seconds * rate)]
        start = time.perf_counter()
        p_right = float(model.predict_proba(window)[0, 1])
        ms = (time.perf_counter() - start) * 1000
        slot.markdown(track(p_right, f"Listening: {seconds:.1f} s of brain signal"),
                      unsafe_allow_html=True)
        time.sleep(0.5)
    answer = "Right" if y_test[trial] == 1 else "Left"
    decoded = "Right" if p_right >= 0.5 else "Left"
    slot.markdown(track(p_right, f"Model says <b>{decoded}</b>. Actual: <b>{answer}</b>. "
                                 f"Model compute time: {ms:.1f} ms."),
                  unsafe_allow_html=True)
    if guess:
        st.write("Your guess was right." if guess == answer else "Your guess was wrong.")

with st.expander("See the brain signals"):
    st.write("C3 sits over the left side of the head and C4 over the right. "
             "The model uses all sensors, not just these two.")
    st.line_chart({n: x_test[trial][names.index(n)] * 1e6 for n in ("C3", "C4")})
    st.caption("Horizontal axis: samples. Vertical axis: microvolts.")
