import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import models, layers
import streamlit as st
from PIL import Image
import pandas as pd
from streamlit_drawable_canvas import st_canvas
import cv2

# --- CONFIGURATION ---
MODEL_NAME = "digit_model.h5"
MODE = "APP"

# --- UI SETTINGS ---
st.set_page_config(page_title="Handwritten Digit Recognition", layout="centered")


def main():
    # Custom CSS for the Blue Dashboard look
    st.markdown("""
        <style>
        .main-header {
            background-color: #2E5090; color: white; padding: 15px;
            border-radius: 10px; text-align: center; margin-bottom: 25px;
        }
        .result-text { font-size: 80px; font-weight: bold; color: #2E5090; text-align: center; }
        .conf-text { font-size: 30px; color: #2E5090; text-align: center; }
        </style>
        <div class="main-header">
            <h1>Handwritten Digit Recognition System</h1>
        </div>
    """, unsafe_allow_html=True)

    if not os.path.exists(MODEL_NAME):
        st.error("Model file not found! Please ensure 'digit_model.h5' is in the folder.")
        return

    model = tf.keras.models.load_model(MODEL_NAME)

    # Sidebar Instructions
    st.sidebar.title("System Controls")
    st.sidebar.info("1. Draw a digit (0-9)\n2. Center it in the box\n3. Use thick strokes")

    # Layout for Input and Results
    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.write("### Drawing Canvas")
        canvas_result = st_canvas(
            fill_color="rgba(255, 255, 255, 0)",
            stroke_width=18,
            stroke_color="#FFFFFF",
            background_color="#000000",
            height=280,
            width=280,
            drawing_mode="freedraw",
            key="canvas",
        )

    # PROCESS AND PREDICT
    if canvas_result.image_data is not None:
        # Convert to Grayscale
        img = cv2.cvtColor(canvas_result.image_data.astype('uint8'), cv2.COLOR_RGBA2GRAY)

        if np.sum(img) > 0:
            # 1. Find bounding box of the digit and crop it (to center it like MNIST)
            coords = cv2.findNonZero(img)
            x, y, w, h = cv2.boundingRect(coords)
            digit_crop = img[y:y + h, x:x + w]

            # 2. Pad to make it square again before resizing
            pad = 20
            digit_square = cv2.copyMakeBorder(digit_crop, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)

            # 3. Resize to 28x28
            img_resized = cv2.resize(digit_square, (28, 28), interpolation=cv2.INTER_AREA)

            # 4. Dilation (Makes strokes thicker to help the AI)
            kernel = np.ones((2, 2), np.uint8)
            img_final = cv2.dilate(img_resized, kernel, iterations=1)

            # 5. Prediction
            processed_input = img_final.reshape(1, 28, 28, 1).astype("float32") / 255
            prediction = model.predict(processed_input, verbose=0)[0]
            digit = np.argmax(prediction)
            confidence = np.max(prediction) * 100

            with col_right:
                st.write("### Prediction Results")
                st.markdown(f"<div class='result-text'>{digit}</div>", unsafe_allow_html=True)
                st.markdown(f"<div class='conf-text'>{confidence:.2f}% Confidence</div>", unsafe_allow_html=True)
                st.image(img_final, caption="What the AI sees (28x28)", width=100)

            # Bar Chart at the bottom
            st.divider()
            st.write("#### Confidence Distribution")
            chart_data = pd.DataFrame({'Digit': list(range(10)), 'Confidence %': prediction * 100})
            st.bar_chart(chart_data.set_index('Digit'), color="#2E5090")
        else:
            with col_right:
                st.info("Awaiting input...")


if __name__ == "__main__":
    main()