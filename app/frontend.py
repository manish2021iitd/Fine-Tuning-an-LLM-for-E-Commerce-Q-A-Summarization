# app/frontend.py
import streamlit as st
import requests

API_URL = "http://localhost:8000/generate"

st.set_page_config(page_title="E-commerce LLM Demo", layout="wide")

st.title("🛒 Fine-tuned E-commerce LLM")
st.write("Generate product descriptions, titles, or Q&A responses using your fine-tuned model.")

with st.form("prompt_form"):
    prompt = st.text_area("Enter your prompt:", height=150, placeholder="e.g., Write a catchy product description for a smart watch...")
    max_new_tokens = st.slider("Max new tokens", min_value=32, max_value=512, value=128, step=16)
    temperature = st.slider("Creativity (temperature)", min_value=0.1, max_value=1.5, value=0.7, step=0.1)
    top_p = st.slider("Top-p (nucleus sampling)", min_value=0.1, max_value=1.0, value=0.9, step=0.05)
    submitted = st.form_submit_button("Generate 🚀")

if submitted and prompt.strip():
    with st.spinner("Generating..."):
        try:
            response = requests.post(
                API_URL,
                json={
                    "prompt": prompt,
                    "max_new_tokens": max_new_tokens,
                    "temperature": temperature,
                    "top_p": top_p,
                },
            )
            if response.status_code == 200:
                output = response.json()["response"]
                st.subheader("Model Output:")
                st.success(output)
            else:
                st.error(f"API Error: {response.status_code} - {response.text}")
        except Exception as e:
            st.error(f"Request failed: {e}")
