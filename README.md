# Mask_Detection
# 🛡️ Mask Detection with Deep Learning  

This project implements a **Face Mask Detection System** using **TensorFlow/Keras** and **OpenCV**. It can classify whether a person is **wearing a mask 😷** or **not wearing a mask 😐** in real time from images, videos, or webcam streams.  

---

## 📌 Features  
- ✅ Train a CNN model on face mask datasets  
- ✅ Real-time detection using OpenCV  
- ✅ Deployed with **Streamlit** for a simple web app  
- ✅ Works on images, video files, and webcam  

---

## 📂 Project Structure  
```
Mask_Detection/
│-- dataset/               # Training dataset (with_mask / without_mask)
│-- models/                # Saved model (.h5)
│-- app.py                 # Streamlit app
│-- train.py               # Model training script
│-- requirements.txt       # Dependencies
│-- README.md              # Project documentation
```

---

## 🚀 Installation  

Clone the repository and set up dependencies:  

```bash
git clone https://github.com/your-username/mask-detection.git
cd mask-detection

# Create virtual environment (optional but recommended)
python -m venv env
source env/bin/activate   # (Linux/Mac)
env\Scripts\activate      # (Windows)

# Install dependencies
pip install -r requirements.txt
```

---

## 🏋️ Training the Model  

If you want to retrain:  
```bash
python train.py
```

The trained model will be saved inside the `models/` folder.  

---

## 🖥️ Running the App  

Run the Streamlit app:  
```bash
streamlit run app.py
```

Then open the local link in your browser (usually `http://localhost:8501`).  

---

## 📦 Requirements  

Main dependencies:  
- TensorFlow / Keras  
- NumPy  
- OpenCV  
- Pillow  
- Streamlit  

(Full list inside `requirements.txt`)  

---

## 📊 Example Results  

| With Mask 😷 | Without Mask 😐 |
|--------------|-----------------|
| ![with](https://via.placeholder.com/200) | ![without](https://via.placeholder.com/200) |

---

## 🙌 Acknowledgements  
- Dataset: [Kaggle Face Mask Detection Dataset](https://www.kaggle.com/datasets/omkargurav/face-mask-dataset)  
- TensorFlow & Keras for deep learning  
- Streamlit for deployment  
