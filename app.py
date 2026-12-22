
import json
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image

from src.model import BrainMRICNN


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models/brain_mri_cnn.pt"
METRICS_PATH = ROOT / "results/test_metrics.json"

CLASS_NAMES = [
    "Meningioma",
    "Glioma",
    "Pituitary tumor",
]

CLASS_FOLDERS = [
    "meningioma",
    "glioma",
    "pituitary",
]

st.set_page_config(
    page_title="Brain MRI Neural Lab",
    page_icon="🧠",
    layout="wide",
)


@st.cache_resource
def load_model():
    torch.set_num_threads(2)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )

    model = BrainMRICNN(num_classes=3)
    model.load_state_dict(
        checkpoint["model_state_dict"]
    )
    model.eval()

    return model


def predict(image, model):
    if image.size != (64, 64):
        raise ValueError(
            "The image must be 64 x 64 pixels."
        )

    pixels = np.asarray(
        image.convert("L"),
        dtype=np.float32
    ) / 255.0

    tensor = (
        torch.from_numpy(pixels)
        .unsqueeze(0)
        .unsqueeze(0)
    )

    with torch.inference_mode():
        logits = model(tensor)
        scores = torch.softmax(
            logits, dim=1
        )[0].tolist()

    return scores


st.title("🧠 Brain MRI Neural Lab")
st.caption(
    "Deep Learning | Computer Vision | PyTorch"
)

st.write(
    "Experimental classification of three categories "
    "of brain tumors in MRI images, "
    "using a convolutional neural network."
)

st.warning(
    "For education and research only. "
    "This system does not detect the presence of tumors, "
    "provide a medical diagnosis, or guide clinical decisions."
)

st.divider()

if not MODEL_PATH.exists():
    st.error("Checkpoint not found in models/.")
    st.stop()

model = load_model()

if METRICS_PATH.exists():
    with METRICS_PATH.open(encoding="utf-8") as file:
        metrics = json.load(file)

    st.subheader("Historical test report")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Accuracy",
        f"{metrics['accuracy']:.2%}"
    )

    col2.metric(
        "Macro F1",
        f"{metrics['macro_f1']:.2%}"
    )

    col3.metric(
        "Majority-class baseline",
        f"{metrics['majority_baseline']:.2%}"
    )

    st.caption(
        "The report is not linked to the current checkpoint by a verified hash. "
        "These historical results cannot be attributed to this checkpoint with certainty."
    )

st.divider()

st.subheader("Classification lab")

source = st.radio(
    "Image source",
    [
        "Local example from the validation set",
        "Upload a processed PNG",
    ],
)

image = None
expected_class = None

if source == "Local example from the validation set":
    category = st.selectbox(
        "Example category",
        CLASS_NAMES,
    )

    category_index = CLASS_NAMES.index(category)

    folder = (
        ROOT
        / "data/processed/mri/val"
        / CLASS_FOLDERS[category_index]
    )

    samples = sorted(folder.glob("*.png"))[:20]

    if not samples:
        st.info(
            "Local examples are unavailable. "
            "Use the option to upload a processed PNG."
        )
    else:
        sample_index = st.selectbox(
            "Select an image",
            range(len(samples)),
            format_func=lambda i: f"Example {i + 1}",
        )

        image = Image.open(
            samples[sample_index]
        ).convert("L")

        expected_class = category

else:
    uploaded = st.file_uploader(
        "Upload a 64 × 64 PNG image",
        type=["png"],
        help=(
            "Use only images previously "
            "processed by this project's pipeline."
        ),
    )

    if uploaded is not None:
        image = Image.open(uploaded).convert("L")

if image is not None:
    left, right = st.columns([1, 2])

    with left:
        display_image = image

        if expected_class is not None:
            display_path = (
                ROOT / "data/display/mri/val"
                / CLASS_FOLDERS[category_index]
                / samples[sample_index].name
            )
            if display_path.exists():
                with Image.open(display_path) as high_res_image:
                    display_image = high_res_image.copy()

        st.image(
            display_image,
            caption="Input image",
            width="stretch",
        )

        if expected_class is not None:
            st.write(
                f"**Dataset label:** {expected_class}"
            )

    with right:
        if image.size != (64, 64):
            st.error(
                "Invalid format. Use a "
                "processed 64 × 64 pixel PNG image."
            )
        else:
            scores = predict(image, model)

            predicted_index = int(
                np.argmax(scores)
            )

            predicted_name = CLASS_NAMES[
                predicted_index
            ]

            st.subheader("Experimental result")
            st.write(
                f"**Predicted class:** {predicted_name}"
            )

            st.caption(
                "The scores below are softmax outputs. "
                "They are not calibrated clinical probabilities."
            )

            for name, score in zip(
                CLASS_NAMES, scores
            ):
                st.progress(
                    float(score),
                    text=f"{name}: {score:.1%}",
                )

            if expected_class is not None:
                if predicted_name == expected_class:
                    st.info(
                        "The prediction matches the label "
                        "for this example."
                    )
                else:
                    st.info(
                        "The prediction differs from the label "
                        "for this example."
                    )

st.divider()

with st.expander("Architecture and limitations"):
    st.write(
        "A compact CNN with three convolutional blocks, "
        "fully connected layers, and classification "
        "into three categories."
    )
    st.write(
        "The model was trained on images resized "
        "to 64 × 64 pixels, with patients separated between splits."
    )
    st.write(
        "The system has no 'no tumor' class, "
        "has not been clinically validated, and must not be "
        "applied to scans from real patients."
    )
    st.write(
        "Evaluation is limited to the dataset "
        "used in this experiment."
    )

st.caption(
    "Brain MRI Neural Lab | Educational Deep Learning Project"
)
