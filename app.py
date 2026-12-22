
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

BASE = Path(__file__).resolve().parent

st.set_page_config(
    page_title="U-Net Pedestrian Segmentation",
    page_icon="🚶",
    layout="wide"
)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        BASE / "pedestrian_unet_final.keras",
        compile=False
    )

model = load_model()

st.title("U-Net Pedestrian Segmentation")
st.write("Deep Learning — Lab 4")
st.caption("Belek Alisherov | Student ID: 55879")

st.sidebar.header("Model Information")
st.sidebar.write("Architecture: U-Net")
st.sidebar.write("Dataset: Penn-Fudan Pedestrian")
st.sidebar.write("Input size: 128 × 128")
st.sidebar.metric("Pixel Accuracy", "90.14%")
st.sidebar.metric("Dice Score", "66.75%")
st.sidebar.metric("IoU", "51.35%")

mode = st.radio(
    "Select image source",
    ["Sample test images", "Upload your own image"]
)

image = None
ground_truth = None

if mode == "Sample test images":
    sample = st.selectbox("Select a test image", range(1, 6))

    image = Image.open(
        BASE / f"sample_images/test_image_{sample}.png"
    ).convert("RGB")

    ground_truth = Image.open(
        BASE / f"sample_images/test_mask_{sample}.png"
    ).convert("L")

else:
    uploaded = st.file_uploader(
        "Upload a street image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded is not None:
        try:
            image = Image.open(uploaded).convert("RGB")
        except Exception:
            st.error("Unable to read this image.")

threshold = st.slider(
    "Segmentation threshold",
    0.1, 0.9, 0.5, 0.05
)

if image is not None:
    resized = image.resize(
        (128, 128), Image.Resampling.BILINEAR
    )
    image_array = np.array(resized).astype(np.float32) / 255.0

    prediction = model.predict(
        image_array[None, ...], verbose=0
    )[0, :, :, 0]

    mask = (prediction >= threshold).astype(np.uint8)

    overlay = np.array(resized).copy()
    overlay[mask == 1] = (
        overlay[mask == 1] * 0.5
        + np.array([0, 255, 0]) * 0.5
    ).astype(np.uint8)

    st.subheader("Segmentation Results")

    cols = st.columns(4 if ground_truth is not None else 3)

    cols[0].image(
        resized, caption="Original Image",
        use_container_width=True
    )

    index = 1

    if ground_truth is not None:
        cols[1].image(
            ground_truth, caption="Ground Truth",
            use_container_width=True
        )
        index = 2

    cols[index].image(
        mask * 255, caption="Predicted Mask",
        use_container_width=True
    )

    cols[index + 1].image(
        overlay, caption="Segmentation Overlay",
        use_container_width=True
    )

    st.metric(
        "Predicted pedestrian area",
        f"{mask.mean() * 100:.2f}%"
    )

    if ground_truth is not None:
        gt = np.array(ground_truth) > 127
        intersection = np.sum(gt & (mask == 1))
        union = np.sum(gt | (mask == 1))

        dice = (2 * intersection + 1e-7) / (
            gt.sum() + mask.sum() + 1e-7
        )

        iou = (intersection + 1e-7) / (union + 1e-7)

        c1, c2 = st.columns(2)
        c1.metric("Image Dice Score", f"{dice:.4f}")
        c2.metric("Image IoU", f"{iou:.4f}")

else:
    st.info("Please upload an image to start segmentation.")

st.divider()
st.subheader("Model Training and Evaluation")

for filename in [
    "training_curves.png",
    "segmentation_predictions.png",
    "dataset_visualization.png"
]:
    path = BASE / filename
    if path.exists():
        st.image(str(path), use_container_width=True)

st.warning(
    "This application is an academic demonstration. "
    "The model may miss pedestrians or incorrectly "
    "segment background regions."
)
