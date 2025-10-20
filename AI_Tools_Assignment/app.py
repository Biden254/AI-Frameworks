import os
import io
import numpy as np
from PIL import Image, ImageOps
import streamlit as st

# Optional: drawing canvas
try:
    from streamlit_drawable_canvas import st_canvas
    HAS_CANVAS = True
except Exception:
    HAS_CANVAS = False

import tensorflow as tf

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'mnist_cnn_model.h5')

st.set_page_config(page_title='MNIST CNN Demo', page_icon='🧠')
st.title('MNIST CNN Demo')
st.write('Upload a grayscale 28x28 digit image or draw a digit (0-9) and view the prediction.')

@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        return tf.keras.models.load_model(MODEL_PATH)
    return None

model = load_model()
if model is None:
    st.warning('Model file not found: mnist_cnn_model.h5. Please run the notebook to train and save the model.')

col1, col2 = st.columns(2)

with col1:
    st.subheader('Upload Image')
    uploaded = st.file_uploader('Upload a 28x28 grayscale PNG/JPG', type=['png', 'jpg', 'jpeg'])

with col2:
    st.subheader('Draw a Digit')
    img_from_canvas = None
    if HAS_CANVAS:
        canvas_result = st_canvas(
            fill_color="#FFFFFF",
            stroke_width=10,
            stroke_color="#000000",
            background_color="#FFFFFF",
            height=280,
            width=280,
            drawing_mode="freedraw",
            key="canvas",
        )
        if canvas_result.image_data is not None:
            img = Image.fromarray((255 - canvas_result.image_data[:, :, 3]).astype(np.uint8))
            # Resize to 28x28 and invert
            img = img.resize((28, 28))
            img_from_canvas = img
    else:
        st.info('Install streamlit-drawable-canvas for drawing support (already in requirements).')


def preprocess(pil_img: Image.Image) -> np.ndarray:
    img = pil_img.convert('L')
    img = ImageOps.invert(img)
    img = img.resize((28, 28))
    arr = np.array(img).astype('float32') / 255.0
    arr = arr.reshape(1, 28, 28, 1)
    return arr


def predict(img_arr: np.ndarray):
    if model is None:
        return None, None
    logits = model.predict(img_arr, verbose=0)
    pred = int(np.argmax(logits, axis=1)[0])
    conf = float(np.max(tf.nn.softmax(logits).numpy()))
    return pred, conf


st.subheader('Prediction')
input_img = None
if uploaded is not None:
    input_img = Image.open(uploaded)
elif img_from_canvas is not None:
    input_img = img_from_canvas

if input_img is not None:
    st.image(input_img, caption='Input', width=140)
    arr = preprocess(input_img)
    pred, conf = predict(arr)
    if pred is not None:
        st.success(f'Prediction: {pred} (confidence: {conf:.3f})')
    else:
        st.error('Model not loaded. Train and save mnist_cnn_model.h5 via the notebook.')
else:
    st.write('Upload or draw a digit to get a prediction.')
