import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf

# ---------------------------
# Load TFLite Model
# ---------------------------
interpreter = tf.lite.Interpreter(model_path="egg_color_model.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Class names (order should match training order)
class_names = ["Black", "Brown", "Violet", "White"]

# ---------------------------
# Streamlit UI
# ---------------------------
st.title("Color Classifier")
st.write("Upload an image to detect the egg color.(brown-black-violet-white")

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Image", width=300)

    # ---------------------------
    # Preprocess Image
    # ---------------------------
    img = img.resize((150, 150))
    img_array = np.array(img, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # ---------------------------
    # Run TFLite Prediction
    # ---------------------------
    interpreter.set_tensor(input_details[0]['index'], img_array)
    interpreter.invoke()
    prediction = interpreter.get_tensor(output_details[0]['index'])[0]

    # ---------------------------
    # Result
    # ---------------------------
    predicted_class = class_names[np.argmax(prediction)]
    confidence = np.max(prediction) * 100

    st.success(f"Predicted Color: **{predicted_class}**")
    st.write(f"Confidence: **{confidence:.2f}%**")
