import streamlit as st
import tensorflow as tf
from io import BytesIO
from PIL import Image

tf.keras.utils.set_random_seed(1)
tf.config.experimental.enable_op_determinism()

st.set_page_config(page_title="X-Ray Classifier", page_icon="🫁", layout="centered")

st.markdown("""
    <style>
        body { background-color: #0e1117; }
        .main { background-color: #0e1117; }

        .header-box {
            background: linear-gradient(135deg, #c0392b, #922b21);
            padding: 20px;
            border-radius: 12px;
            text-align: center;
            margin-bottom: 30px;
            box-shadow: 0 4px 15px rgba(192, 57, 43, 0.4);
        }
        .header-box h1 {
            color: white;
            font-size: 2rem;
            margin: 0;
            letter-spacing: 1px;
        }
        .header-box p {
            color: #f5b7b1;
            margin: 6px 0 0;
            font-size: 0.95rem;
        }

        .result-box {
            padding: 20px;
            border-radius: 12px;
            text-align: center;
            margin-top: 20px;
        }
        .result-normal {
            background-color: #1e8449;
            box-shadow: 0 4px 15px rgba(30, 132, 73, 0.4);
        }
        .result-pneumonia {
            background-color: #c0392b;
            box-shadow: 0 4px 15px rgba(192, 57, 43, 0.4);
        }
        .result-box h2 {
            color: white;
            font-size: 1.6rem;
            margin: 0;
        }
        .result-box p {
            color: rgba(255,255,255,0.85);
            font-size: 1rem;
            margin-top: 6px;
        }

        .stButton > button {
            background: linear-gradient(135deg, #c0392b, #922b21);
            color: white;
            border: none;
            padding: 12px 40px;
            font-size: 1rem;
            border-radius: 8px;
            width: 100%;
            cursor: pointer;
            transition: opacity 0.2s;
        }
        .stButton > button:hover {
            opacity: 0.85;
        }

        .upload-section {
            background-color: #1a1d23;
            padding: 20px;
            border-radius: 12px;
            border: 1px solid #2c2f36;
        }
    </style>
""", unsafe_allow_html=True)

st.markdown("""
    <div class="header-box">
        <h1>🫁 X-Ray Image Classifier</h1>
        <p>AI-powered Pneumonia Detection from Chest X-Rays</p>
    </div>
""", unsafe_allow_html=True)

img_size = 100
CATEGORIES = ['NORMAL', 'PNEUMONIA']

@st.cache_resource
def load_model():
    return tf.keras.models.load_model('custom_pre_trained_model_10.h5')

model = load_model()


def load_classifier():
    st.markdown('<div class="upload-section">', unsafe_allow_html=True)
    file = st.file_uploader("📂 Upload a Chest X-Ray Image", type=["jpg", "jpeg", "png"])
    st.markdown('</div>', unsafe_allow_html=True)

    if file is not None:
        st.markdown("<br>", unsafe_allow_html=True)
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**📷 Uploaded Image**")
            st.image(file, width=300)

        with BytesIO(file.read()) as buf:
            img = Image.open(buf).copy()
        img = img.resize((img_size, img_size))
        new_array = tf.keras.preprocessing.image.img_to_array(img)
        new_array = new_array.reshape(-1, img_size, img_size, 3)

        with col2:
            st.markdown("**🔍 Prediction**")
            if st.button("Predict"):
                with st.spinner("Analyzing X-Ray..."):
                    prediction = model.predict(new_array / 255.0)
                    confidence = round(prediction[0][0] * 100, 2)
                    label = CATEGORIES[int(round(prediction[0][0]))]
                    css_class = "result-pneumonia" if label == "PNEUMONIA" else "result-normal"
                    icon = "⚠️" if label == "PNEUMONIA" else "✅"

                st.markdown(f"""
                    <div class="result-box {css_class}">
                        <h2>{icon} {label}</h2>
                        <p>Confidence: {confidence}%</p>
                    </div>
                """, unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown("**Confidence Score**")
                st.progress(int(confidence))


def main():
    load_classifier()


if __name__ == "__main__":
    main()
