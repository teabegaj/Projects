import streamlit as st
import requests
from PIL import Image

st.set_page_config(page_title="AI Animal Classifier")
st.title("🐾 Cat vs Dog Classifier")
st.write("Upload an image and the CNN model will tell you what's in it!")

# Sidebar for metrics
st.sidebar.header("Model Info")
if st.sidebar.button("Get Model Metrics"):
    res = requests.get("http://localhost:8000/metrics")
    st.sidebar.json(res.json())

# Main Upload Component
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image', use_column_width=True)
    
    if st.button("Predict"):
        with st.spinner('Analyzing...'):
            # Prepare file for API request
            files = {"file": uploaded_file.getvalue()}
            response = requests.post("http://localhost:8000/predict", files=files)
            
            if response.status_code == 200:
                result = response.json()
                st.success(f"Prediction: **{result['prediction'].upper()}**")
                st.info(f"Confidence Score: **{result['confidence'] * 100:.2f}%**")
                st.progress(result['confidence'])
            else:
                st.error("Error connecting to the Backend API.")