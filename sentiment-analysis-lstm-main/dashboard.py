import streamlit as st
import requests

st.set_page_config(page_title="AI Sentiment Analysis", layout="centered")

st.title("🎬 Movie Review Sentiment AI")
st.write("This tool uses an **LSTM (Recurrent Neural Network)** to analyze review sentiment.")

# Input Section
text_input = st.text_area("Enter a movie review:", height=150, placeholder="The cinematography was brilliant but the plot was weak...")

if st.button("Analyze Sentiment"):
    if text_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        # Call FastAPI
        with st.spinner('Thinking...'):
            try:
                response = requests.post("http://localhost:8000/predict", json={"text": text_input})
                result = response.json()
                
                # Visual Results
                st.divider()
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("Result")
                    color = "green" if result["prediction"] == "positive" else "red"
                    st.markdown(f"### :{color}[{result['prediction'].upper()}]")
                
                with col2:
                    st.subheader("Confidence")
                    st.write(f"{result['confidence']*100:.2f}%")
                    st.progress(result["confidence"])
                    
            except Exception as e:
                st.error(f"Error: Could not connect to API. Is FastAPI running? ({e})")

# Sidebar Metrics
st.sidebar.header("Model Info")
if st.sidebar.button("Get Model Metrics"):
    res = requests.get("http://localhost:8000/metrics")
    st.sidebar.json(res.json())