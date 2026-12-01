import streamlit as st
import numpy as np
import h5py
from PIL import Image, ImageOps
from pathlib import Path

st.set_page_config(
    page_title="Handwritten Digit Recognition",
    page_icon="🔢",
    layout="centered"
)

st.title("🔢 Handwritten Digit Recognition")
st.write("Upload a handwritten digit image to recognize it.")
st.divider()

# Find the weights file in the project folder
WEIGHTS_PATH = Path(__file__).parent / "handwritten_digit_model.weights.h5"

@st.cache_resource
def load_model():
    with h5py.File(WEIGHTS_PATH, "r") as weights:
        layers = weights["layers"]
        model_weights = {}
        for layer_name in ("conv2d", "conv2d_1", "dense", "dense_1"):
            model_weights[f"{layer_name}_kernel"] = np.array(
                layers[layer_name]["vars"]["0"], dtype=np.float32
            )
            model_weights[f"{layer_name}_bias"] = np.array(
                layers[layer_name]["vars"]["1"], dtype=np.float32
            )
    return model_weights


def conv2d(image, kernel, bias):
    height, width, channels = image.shape
    output = np.zeros(
        (height - 2, width - 2, kernel.shape[3]),
        dtype=np.float32,
    )
    for y in range(height - 2):
        for x in range(width - 2):
            patch = image[y:y + 3, x:x + 3, :]
            output[y, x] = np.tensordot(patch, kernel, axes=([0, 1, 2], [0, 1, 2])) + bias
    return np.maximum(output, 0)


def max_pool(image):
    height = image.shape[0] // 2
    width = image.shape[1] // 2
    pooled = image[:height * 2, :width * 2, :].reshape(
        height, 2, width, 2, image.shape[2]
    )
    pooled = pooled.transpose(0, 2, 1, 3, 4)
    return pooled.max(axis=(2, 3))


def predict_digit(model, image):
    output = conv2d(image[0, :, :, 0:1], model["conv2d_kernel"], model["conv2d_bias"])
    output = max_pool(output)
    output = conv2d(output, model["conv2d_1_kernel"], model["conv2d_1_bias"])
    output = max_pool(output)

    flattened = output.reshape(1, -1)
    hidden = np.maximum(flattened @ model["dense_kernel"] + model["dense_bias"], 0)
    logits = hidden @ model["dense_1_kernel"] + model["dense_1_bias"]
    logits = logits - np.max(logits)
    probabilities = np.exp(logits) / np.sum(np.exp(logits))
    return probabilities[0]


if not WEIGHTS_PATH.exists():

    st.error("Model weights file not found!")
    st.write("Expected file location:")
    st.code(str(WEIGHTS_PATH))
    st.stop()

try:

    model = load_model()
    st.success("CNN weights loaded successfully!")

except Exception as e:

    st.error("Unable to load model weights.")
    st.exception(e)
    st.stop()


# Preprocess uploaded image
def preprocess_image(image):

    image = image.convert("L")
    image = ImageOps.autocontrast(image)
    image = image.resize((28, 28))

    image_array = np.array(image)

    if image_array.mean() > 127:
        image_array = 255 - image_array

    image_array = image_array.astype("float32") / 255.0
    image_array = image_array.reshape(1, 28, 28, 1)

    return image_array


# Upload image
uploaded_file = st.file_uploader(
    "Upload a handwritten digit image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    try:

        image = Image.open(uploaded_file)

        st.subheader("Uploaded Image")
        st.image(image, width=250)

        if st.button("Recognize Digit", type="primary"):

            processed_image = preprocess_image(image)

            predictions = predict_digit(model, processed_image)

            predicted_digit = int(np.argmax(predictions))
            confidence = float(np.max(predictions)) * 100

            st.success("Prediction completed!")

            st.metric("Predicted Digit", predicted_digit)
            st.metric("Confidence", f"{confidence:.2f}%")

            st.subheader("Prediction Probabilities")

            for digit, probability in enumerate(predictions):

                st.write(
                    f"Digit {digit}: {probability * 100:.2f}%"
                )

    except Exception as e:

        st.error("Image processing failed.")
        st.exception(e)

else:

    st.info("Please upload a handwritten digit image.")

st.divider()
st.caption("Built with Python, TensorFlow, CNN and Streamlit.")