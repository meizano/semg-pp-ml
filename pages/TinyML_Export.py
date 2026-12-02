r"""
TinyML Export - train on acquisition data, export TFLite int8 and device headers
"""
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import streamlit as st

from semg_pp_ml.config.models import ExperimentConfig
from semg_pp_ml.export.tinyml import export_tinyml

st.set_page_config(page_title="TinyML Export - sEMG Platform", page_icon="⚡", layout="wide")

st.title("TinyML & Embedded Export")
st.caption(
    "Train a tiny model on semg-acquisition CSV recordings and write what the nRF52840 needs: "
    "a TFLite int8 model, `model_data.h`, `preproc_params.h`, `test_vectors.h`, and a report. "
    "The same export runs from the command line: `semg export-tinyml`."
)

st.subheader("1. Recordings")
data_dir = st.text_input("semg-acquisition CSV folder", "data/acquisition")
if not Path(data_dir).is_dir():
    st.warning(f"`{data_dir}` is not a folder. Point this at a folder of session CSV files.")
    st.stop()

st.subheader("2. Model and input")
col1, col2, col3 = st.columns(3)
with col1:
    model_type = st.selectbox(
        "Model", ["tiny_feature_mlp", "tiny_cnn"],
        format_func=lambda m: {"tiny_feature_mlp": "Model A: feature MLP (30 features)",
                               "tiny_cnn": "Model B: tiny 1D CNN (200 x 6 window)"}[m])
with col2:
    prep = st.selectbox("Preprocessing", ["deployable", "deployable_kalman"],
                        help="Causal device filter; the Kalman step is optional.")
with col3:
    epochs = st.number_input("Epochs", value=30, min_value=1, max_value=500)

st.subheader("3. Run")
if st.button("Train and export", type="primary", use_container_width=True):
    config = ExperimentConfig()
    config.dataset.source = "acquisition"
    config.dataset.root = Path(data_dir)
    config.training.epochs = int(epochs)
    out_dir = Path("outputs/tinyml_export") / f"{model_type}_{prep}"
    with st.spinner("Training, quantising and writing the headers (this can take a few minutes)..."):
        try:
            report = export_tinyml(config, model_type, prep, out_dir)
        except Exception as e:  # show the error in the page, not a traceback page
            st.error(f"Export failed: {e}")
            st.stop()

    verdict = "PASS" if report["within_2pct"] else "FAIL"
    st.success(f"Export written to `{out_dir}`. Accuracy check: {verdict} (limit 2 points).")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy, float", f"{report['accuracy_float'] * 100:.2f}%")
    m2.metric("Accuracy, int8", f"{report['accuracy_int8'] * 100:.2f}%")
    m3.metric("Gap (points)", f"{report['accuracy_gap_pct_points']:.2f}")
    m4.metric("Flash (model)", f"{report['tflite_bytes'] / 1024:.1f} KB")
    st.caption(f"{report['params']} parameters, {report['macs_per_window']} MACs per window. "
               "RAM arena is measured on the device, not here.")

    st.markdown("#### Files")
    for name in ["model_data.h", "preproc_params.h", "test_vectors.h", "report.md"]:
        path = out_dir / name
        st.download_button(f"Download {name}", path.read_bytes(), file_name=name)
    st.markdown(Path(out_dir / "report.md").read_text(encoding="utf-8"))
