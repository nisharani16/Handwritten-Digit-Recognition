import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

# --- CONFIGURATION ---
MODEL_NAME = "digit_model.h5"
MODE = "APP"  # Change to "APP" after training is complete


# --- WEEK 2 & 3: DATA & ARCHITECTURE ---
def get_data():
    mnist = tf.keras.datasets.mnist
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    # Normalize and Reshape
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
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model


# --- WEEK 4, 5, & 6: TRAINING, EVAL, & SAVING ---
if MODE == "TRAIN":
    print("--- Phase: Training & Evaluation ---")
    (x_train, y_train), (x_test, y_test) = get_data()
    model = build_cnn()

    # Train
    history = model.fit(x_train, y_train, epochs=5, validation_split=0.1)

    # Evaluate
    loss, acc = model.evaluate(x_test, y_test)
    print(f"\nFinal Test Accuracy: {acc * 100:.2f}%")

    # Save Model (Week 6)
    model.save(MODEL_NAME)
    print(f"Model saved as {MODEL_NAME}")

# --- WEEK 7: DEPLOYMENT (STREAMLIT) ---
# Note: To run this part, you usually run: streamlit run your_script.py
elif MODE == "APP":
    import streamlit as st
    from PIL import Image

    st.title("🔢 Handwritten Digit Classifier")
    st.write("Upload an image of a handwritten digit (0-9)")

    if not os.path.exists(MODEL_NAME):
        st.error("Model file not found! Please run in TRAIN mode first.")
    else:
        model = tf.keras.models.load_model(MODEL_NAME)
        uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])

        if uploaded_file is not None:
            # Pre-process uploaded image to match MNIST format
            img = Image.open(uploaded_file).convert('L').resize((28, 28))
            img_array = np.array(img).astype("float32") / 255
            img_array = img_array.reshape(1, 28, 28, 1)

            # Predict
            prediction = model.predict(img_array)
            predicted_digit = np.argmax(prediction)
            confidence = np.max(prediction)

            st.image(img, caption='Processed Image', width=150)
            st.success(f"Prediction: {predicted_digit}")
            st.info(f"Confidence: {confidence * 100:.2f}%")