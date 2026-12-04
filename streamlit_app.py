"""Streamlit user interface for the brain tumor MRI XAI demo. The model and the methods live in xai_core.py."""
import os
import threading
import time

import streamlit as st
from PIL import Image

from xai_core import CLASS_NAMES, Explainer, load_model, overlay

# The trained weights are not stored in this repository. They are downloaded once from a public
# Hugging Face *model* repository (model repositories are free). Replace the value below with yours,
# or set HF_MODEL_REPO in the app's Secrets / environment.
HF_MODEL_REPO = "YOUR_HF_USERNAME/brain-tumor-resnet50"
CHECKPOINT_NAME = "resnet50_best.pth"

st.set_page_config(page_title="Brain tumor MRI XAI demo", page_icon="🧠", layout="wide")


def _model_repo():
    try:
        if "HF_MODEL_REPO" in st.secrets:
            return st.secrets["HF_MODEL_REPO"]
    except Exception:  # no secrets file (e.g. running locally)
        pass
    return os.environ.get("HF_MODEL_REPO", HF_MODEL_REPO)


@st.cache_resource(show_spinner="Loading the ResNet50 model (first visit only)...")
def get_explainer():
    path = CHECKPOINT_NAME
    if not os.path.exists(path):  # not a local copy -> download from the Hugging Face model repository
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(repo_id=_model_repo(), filename=CHECKPOINT_NAME)
    return Explainer(load_model(path)), threading.Lock()


st.title("Brain tumor MRI classification with three explanation methods")
st.markdown(
    "Upload a contrast-enhanced T1-weighted brain MRI slice. A ResNet50, fine-tuned on the Figshare brain tumor "
    "dataset (meningioma, glioma, pituitary tumor), predicts the tumor type, and three explanation methods show "
    "which image regions supported that prediction:\n\n"
    "* **Grad-CAM** (activation-based, 7 × 7 map from the last residual block)\n"
    "* **Integrated Gradients** (gradient-based, pixel-level; black reference, 50 steps)\n"
    "* **Occlusion** (perturbation-based; 16 × 16 patches replaced by a blurred copy of the image)\n\n"
    "The settings are the same as in the thesis. Grad-CAM takes about a second; Integrated Gradients and "
    "Occlusion take longer on the free CPU hardware."
)
st.warning(
    "**Research demo only — not for clinical use.** The model was trained on one public dataset of 2D slices and "
    "knows only three tumor types; it has no \"no tumor\" class, so it will name a tumor type for any image. In the "
    "thesis, the explanation methods often disagreed, and a map that covers the tumor is not proof that the model "
    "used that region. Do not upload images that identify a patient."
)

left, right = st.columns(2)
with left:
    source = st.radio("Image", ["Test-set example", "Upload my own"], horizontal=True)
    if source == "Test-set example":
        cls = st.selectbox("Example (one per class, from held-out test patients)", CLASS_NAMES)
        image = Image.open(f"examples/example_{cls}.png")
    else:
        up = st.file_uploader("MRI slice (PNG or JPG)", type=["png", "jpg", "jpeg"])
        image = Image.open(up) if up is not None else None
    if image is not None:
        st.image(image.convert("L"), caption="Input slice", width=300)
    methods = st.multiselect("Explanation methods", ["Grad-CAM", "Integrated Gradients", "Occlusion"],
                             default=["Grad-CAM", "Integrated Gradients", "Occlusion"])
    run = st.button("Classify and explain", type="primary", disabled=image is None)

if run and image is not None:
    try:
        explainer, lock = get_explainer()
    except Exception as err:
        st.error(f"Could not load the model weights from the Hugging Face repository '{_model_repo()}'. "
                 f"Check HF_MODEL_REPO and that the repository is public and contains {CHECKPOINT_NAME}. "
                 f"Details: {err}")
        st.stop()
    with lock:  # one computation at a time: the explanation hooks are shared between visitors
        x, probs, target, gray = explainer.predict(image)
        maps, timings = {}, []
        for name in methods:
            with st.spinner(f"Computing {name}..."):
                t0 = time.time()
                maps[name] = overlay(gray, explainer.methods[name](x, target))
                timings.append(f"{name}: {time.time() - t0:.1f} s")

    with right:
        st.subheader("Class probabilities")
        for c, p in sorted(zip(CLASS_NAMES, probs), key=lambda t: -t[1]):
            st.progress(float(p), text=f"{c}: {p:.1%}")
        st.markdown(f"**Predicted class:** {CLASS_NAMES[target]} ({probs[target]:.1%}). "
                    f"All maps explain this predicted class.")
        st.caption("Computation time: " + (", ".join(timings) or "no map selected"))

    if maps:
        cols = st.columns(len(maps))
        for col, (name, img) in zip(cols, maps.items()):
            col.image(img, caption=name, width="stretch")

st.divider()
st.markdown(
    "**Thesis:** Faithfulness and Localization of Explainable AI Methods for Brain Tumor MRI Classification "
    "(Adhara Paul, Department of Software Engineering, Daffodil International University).  \n"
    "**Data:** Cheng, J. (2015), Figshare brain tumor dataset, https://doi.org/10.6084/m9.figshare.1512427 "
    "(CC BY 4.0); the example images come from the held-out test patients."
)
