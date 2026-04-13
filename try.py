import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import models, layers
import streamlit as st
from PIL import Image
import pandas as pd

# --- CONFIGURATION ---
MODEL_NAME = "digit_model.h5"
# Toggle this: Run "TRAIN" first, then switch to "APP"
MODE = "APP"


# --- DATA & MODEL ARCHITECTURE ---
def get_data():
    mnist = tf.keras.datasets.mnist
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    x_train = x_train.reshape(-1, 28, 28, 1).astype("float32") / 255
    x_test = x_test.reshape(-1, 28, 28, 1).astype("float32") / 255
    return (x_train, y_train), (x_test, y_test)


def build_cnn():
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(10, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model


# --- PHASE 1: TRAINING ---
if MODE == "TRAIN":
    st.write("Training mode active. Check your PyCharm console for progress...")
    (x_train, y_train), (x_test, y_test) = get_data()
    model = build_cnn()
    model.fit(x_train, y_train, epochs=5, validation_split=0.1)
    model.save(MODEL_NAME)
    print(f"Model saved successfully as {MODEL_NAME}")

# --- PHASE 2: DASHBOARD (APP) ---
elif MODE == "APP":
    st.set_page_config(page_title="Handwritten Digit Recognition", layout="centered")

    # Custom Blue Header Styling
    st.markdown("""
        <style>
        .main-header {
            background-color: #2E5090;
            color: white;
            padding: 15px;
            border-radius: 10px;
            text-align: center;
            margin-bottom: 25px;
        }
        </style>
        <div class="main-header">
            <h1>Handwritten Digit Recognition</h1>
        </div>
    """, unsafe_allow_html=True)

    if not os.path.exists(MODEL_NAME):
        st.error(f"Error: '{MODEL_NAME}' not found. Change MODE to 'TRAIN' and run once first.")
    else:
        # Load the "Saved Brain"
        model = tf.keras.models.load_model(MODEL_NAME)

        # Sidebar for file upload
        st.sidebar.header("Controls")
        uploaded_file = st.sidebar.file_uploader("Upload a digit image", type=["png", "jpg", "jpeg"])

        if uploaded_file:
            # 1. Process Image
            img = Image.open(uploaded_file).convert('L').resize((28, 28))
            img_array = np.array(img).astype("float32") / 255
            img_array = img_array.reshape(1, 28, 28, 1)

            # 2. Prediction
            prediction = model.predict(img_array, verbose=0)[0]
            predicted_digit = np.argmax(prediction)
            confidence = np.max(prediction) * 100

            # 3. Display Results in 3 Columns
            col1, col2, col3 = st.columns(3)

            with col1:
                st.markdown("<p style='text-align: center; font-weight: bold;'>Input Image</p>", unsafe_allow_html=True)
                # Updated to avoid warning:
                st.image(img, width=150)

            with col2:
                st.markdown("<p style='text-align: center; font-weight: bold;'>Predicted Digit</p>",
                            unsafe_allow_html=True)
                # Corrected unsafe_allow_html here:
                st.markdown(
                    f"<h1 style='text-align: center; color: #2E5090; font-size: 100px; margin-top: -20px;'>{predicted_digit}</h1>",
                    unsafe_allow_html=True)

            with col3:
                st.markdown("<p style='text-align: center; font-weight: bold;'>Confidence</p>", unsafe_allow_html=True)
                st.markdown(
                    f"<h1 style='text-align: center; color: #2E5090; font-size: 40px; margin-top: 10px;'>{confidence:.1f}%</h1>",
                    unsafe_allow_html=True)

            st.divider()

            # 4. Confidence Chart
            st.markdown("<p style='font-weight: bold;'>Confidence Scores per Digit:</p>", unsafe_allow_html=True)
            chart_data = pd.DataFrame({
                'Digit': [str(i) for i in range(10)],
                'Confidence (%)': prediction * 100
            })
            st.bar_chart(chart_data.set_index('Digit'), color="#2E5090")

        else:
            st.info("👈 Upload a handwritten digit image from the sidebar to test the model.")