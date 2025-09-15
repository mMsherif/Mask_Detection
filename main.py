import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# ---------- Load model ----------
MODEL_PATH = "vgg19_finetuned.keras"  # adjust if different
try:
    model = tf.keras.models.load_model(MODEL_PATH)
except Exception as e:
    st.error(f"Failed to load model '{MODEL_PATH}': {e}")
    st.stop()

# ---------- Preprocessing ----------
def preprocess_image(pil_image, target_size=(224, 224)):
    # Ensure 3 channels
    img = pil_image.convert("RGB")
    img = img.resize(target_size)
    arr = np.asarray(img).astype("float32") / 255.0
    arr = np.expand_dims(arr, axis=0)  # shape (1, H, W, 3)
    return arr

# ---------- UI ----------
st.title("😷 Mask Detection App")
st.write("Upload an image to check if the person is wearing a mask.")

debug = st.checkbox("Show debug info", value=False)

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
if uploaded_file is not None:
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Image", use_column_width=True)

    # preprocess according to training (you used 224x224)
    processed = preprocess_image(img, target_size=(224, 224))

    # Run prediction
    try:
        pred = model.predict(processed)
    except Exception as e:
        st.error(f"Error during prediction: {e}")
        st.stop()

    # Debug info
    if debug:
        st.write("Model input shape:", getattr(model, "input_shape", None))
        st.write("Model output shape:", getattr(model, "output_shape", None))
        st.write("Raw prediction array:", pred)
        st.write("Prediction shape:", pred.shape)

    # Interpret prediction robustly:
    # Your training used class_mode='binary' (output is single sigmoid -> shape (1,1))
    if pred.ndim == 2 and pred.shape[1] == 1:
        prob_mask = float(pred[0][0])  # probability for class 1
        # In your training: 1 = WithMask, 0 = WithoutMask
        if prob_mask >= 0.5:
            st.success(f"✅ Mask Detected — confidence: {prob_mask:.2%}")
        else:
            st.error(f"🚫 No Mask Detected — confidence: {(1-prob_mask):.2%}")
    # If model returns softmax (multi-class):
    elif pred.ndim == 2 and pred.shape[1] > 1:
        class_idx = int(np.argmax(pred, axis=1)[0])
        class_prob = float(np.max(pred, axis=1)[0])
        # ASSUMPTION: class index 1 => WithMask (matches your labels)
        if class_idx == 1:
            st.success(f"✅ Mask Detected (class {class_idx}) — confidence: {class_prob:.2%}")
        else:
            st.error(f"🚫 No Mask Detected (class {class_idx}) — confidence: {class_prob:.2%}")
    else:
        st.warning(f"Unhandled prediction shape: {pred.shape}. See debug info.")
