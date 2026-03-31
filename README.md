# 🫁 Chest X-Ray Pneumonia Classifier

A deep learning-powered web application that detects **Pneumonia** from Chest X-Ray images using a Convolutional Neural Network (CNN), built with TensorFlow and Streamlit.

---

## 🚀 Demo

Upload a chest X-ray image and the model will instantly classify it as **NORMAL** or **PNEUMONIA** along with a confidence score.

---

## 🧠 Model

- Architecture: Custom Pre-trained CNN
- Input Size: `100 x 100 x 3`
- Output: Binary classification — `NORMAL` / `PNEUMONIA`
- Framework: TensorFlow / Keras
- Model File: `custom_pre_trained_model_10.h5`

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python | Core language |
| TensorFlow / Keras | Deep learning model |
| Streamlit | Web application UI |
| Pillow (PIL) | Image processing |

---

## 📁 Project Structure

```
CNN_Project/
├── ImageClassifier.py          # Main Streamlit app
├── custom_pre_trained_model_10.h5  # Trained CNN model
├── requirements.txt            # Project dependencies
└── README.md                   # Project documentation
```

---

## ⚙️ Setup & Installation

**1. Clone the repository**
```bash
git clone https://github.com/Ronitparmar13/chest-xray-pneumonia-classifier.git
cd chest-xray-pneumonia-classifier
```

**2. Create and activate a virtual environment**
```bash
python3 -m venv venv
source venv/bin/activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Run the app**
```bash
streamlit run ImageClassifier.py
```

---

## 📊 How It Works

1. User uploads a chest X-ray image (JPG/PNG)
2. Image is resized to `100x100` and normalized
3. The CNN model predicts the probability of Pneumonia
4. Result is displayed with a confidence score and progress bar

---

## 📦 Dataset

The model was trained on the [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) dataset from Kaggle.

| Class | Description |
|-------|-------------|
| NORMAL | Healthy lung X-ray |
| PNEUMONIA | Pneumonia-infected lung X-ray |

---

## 📸 Screenshots

> Upload a chest X-ray → Get instant AI-powered diagnosis with confidence score.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

## 👤 Author

**Ronit Parmar**  
GitHub: [@Ronitparmar13](https://github.com/Ronitparmar13)
