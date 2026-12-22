"""Public, fixed-example demonstration; no patient uploads."""
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image

from src.model import BrainMRICNN

ROOT = Path(__file__).resolve().parent
LABELS = ["Meningioma", "Glioma", "Pituitary tumor"]
SLUGS = ["meningioma", "glioma", "pituitary"]

st.set_page_config(page_title="Brain MRI Neural Lab", page_icon="🧠", layout="wide")
st.markdown("""<style>
.stApp {background: #f5f7f3; color: #183c32;}
.block-container {max-width: 1100px; padding-top: 3rem;}
h1, h2, h3 {color: #183c32; letter-spacing: -.025em;}
section[data-testid="stSidebar"] {background: #e8f0e9;}
</style>""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    torch.set_num_threads(2)
    checkpoint = torch.load(ROOT / "models/brain_mri_cnn.pt", map_location="cpu", weights_only=True)
    model = BrainMRICNN(num_classes=3)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model

st.caption("RESEARCH PORTFOLIO  /  COMPUTER VISION")
st.title("Brain MRI Neural Lab")
st.markdown("Explore how a convolutional neural network processes brain MRI slices from a published research dataset.")
st.warning("Educational research prototype only. It cannot detect whether a tumor is present and must not be used for diagnosis or clinical decisions. It has no healthy class.")
st.divider()

with st.sidebar:
    st.subheader("About this workspace")
    st.write("A fixed selection of research images and an existing PyTorch model. No personal image uploads are available in this public demo.")
    st.markdown("[Dataset and citation](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427)")
    st.markdown("[Source code](https://github.com/PatricioSva/brain-mri-neural-lab)")

left, right = st.columns([1.1, 1], gap="large")
with left:
    st.subheader("01 / Explore an image")
    label = st.selectbox("Research dataset label", LABELS)
    idx = LABELS.index(label)
    st.image(str(ROOT / "examples/display" / f"{SLUGS[idx]}.png"), caption=f"Validation-set research slice · dataset label: {label}", width="stretch")
    st.caption("Display image is intensity-normalized. The model receives a separately prepared 64 × 64 version of the same slice.")
with right:
    st.subheader("02 / Inspect the model")
    st.write("The network assigns a score to each of three tumor categories represented in its training data.")
    st.info("Scores are relative model outputs, not calibrated probabilities or measures of clinical risk. The selected examples are from the validation split, not an independent test.")
    if st.button("Run example", type="primary"):
        with Image.open(ROOT / "examples/input" / f"{SLUGS[idx]}.png") as image:
            pixels = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
        if pixels.shape != (64, 64):
            st.error("The example input has an unexpected size.")
            st.stop()
        with torch.inference_mode():
            scores = torch.softmax(load_model()(torch.from_numpy(pixels)[None, None]), dim=1)[0].tolist()
        st.markdown(f"**Highest model score:** {LABELS[int(np.argmax(scores))]}")
        for name, score in zip(LABELS, scores):
            st.write(f"{name}: {score:.1%}")
            st.progress(float(score))
        st.caption("The dataset label is shown for context; a single example does not establish model performance.")
    st.markdown("#### How it works")
    st.write("A normalized slice passes through convolution, pooling and classification layers. The three output scores sum to one.")

st.divider()
st.caption("Images: Cheng et al., Brain Tumor Dataset, CC BY 4.0. Intensity-normalized and resized versions; see the repository for attribution and limitations.")
