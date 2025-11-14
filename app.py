import streamlit as st
import numpy as np
import cv2
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from PIL import Image

# ----------------------------
# PAGE SETUP
# ----------------------------
st.set_page_config(page_title="🌿 Plant Disease Detector", layout="centered")
st.title("🌱 Plant Disease Detection Web App")
st.write("Upload a leaf image to predict whether it's healthy or diseased!")

# ----------------------------
# CHECK DATASET
# ----------------------------

DATASET_PATH = "dataset"

if not os.path.exists(DATASET_PATH):
    st.error("❌ Dataset folder not found! Create a folder named 'dataset' in this project.")
    st.stop()

class_folders = [f for f in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, f))]

if len(class_folders) < 2:
    st.error("⚠ Dataset must contain at least TWO labeled folders (Example: healthy, diseased).")
    st.write("Detected folders:", class_folders)
    st.stop()

# Check if folders contain images
empty = []
for folder in class_folders:
    folder_path = os.path.join(DATASET_PATH, folder)
    images = [f for f in os.listdir(folder_path) if f.lower().endswith(("jpg", "jpeg", "png"))]
    
    if len(images) == 0:
        empty.append(folder)

if empty:
    st.error(f"⚠ These folders have NO images: {', '.join(empty)}")
    st.stop()

st.success("✅ Dataset Verified: All folders contain images.")

# ----------------------------
# TRAIN / LOAD MODEL
# ----------------------------

MODEL_FILE = "plant_model.pkl"

def extract_features(image):
    image = cv2.resize(image, (128, 128))
    return image.flatten() / 255.0

if not os.path.exists(MODEL_FILE):
    st.info("⌛ Training model for the first time... Please wait...")

    X, y = [], []

    for label, folder in enumerate(class_folders):
        folder_path = os.path.join(DATASET_PATH, folder)
        for file in os.listdir(folder_path):
            img_path = os.path.join(folder_path, file)
            img = cv2.imread(img_path)
            if img is not None:
                X.append(extract_features(img))
                y.append(label)

    if len(set(y)) < 2:
        st.error("❌ Training failed: Only one class found. Add more labeled folders.")
        st.stop()

    X = np.array(X)
    y = np.array(y)

    st.write("Loaded labels:", y)
    st.write("Label counts:", np.unique(y, return_counts=True))

    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train models
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)

    svm_model = SVC(kernel="linear", probability=True)
    svm_model.fit(X_train, y_train)

    rf_acc = accuracy_score(y_test, rf_model.predict(X_test))
    svm_acc = accuracy_score(y_test, svm_model.predict(X_test))

    best_model = rf_model if rf_acc >= svm_acc else svm_model
    joblib.dump(best_model, MODEL_FILE)

    st.success(f"🎉 Model trained successfully! Best Model Accuracy: {max(rf_acc, svm_acc):.2f}")

else:
    st.success("📦 Model loaded successfully (no need to retrain).")

model = joblib.load(MODEL_FILE)

# ----------------------------
# IMAGE UPLOAD
# ----------------------------

uploaded_file = st.file_uploader("📤 Upload a leaf image...", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    img_array = np.array(image)
    features = extract_features(img_array).reshape(1, -1)
    prediction = model.predict(features)[0]

    st.write(f"### 🧾 Prediction: **{class_folders[prediction]}** 🌿")
