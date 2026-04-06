import streamlit as st
from src.predict import predict_news
from PIL import Image

st.title("📰 Fake News Detector")

user_input = st.text_area("Enter news text")

if st.button("Predict"):
    if user_input:
        result = predict_news(user_input)
        st.success(f"Prediction: {result}")
    else:
        st.warning("Enter some text")
st.subheader("Dataset Insight")
image = Image.open("data/distribution.png")
st.image(image)