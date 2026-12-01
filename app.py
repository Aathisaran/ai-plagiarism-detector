import streamlit as st
import base64
import os
import torch
import re
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from analytics import TextAnalyticsEngine
from plagiarism_detector import HybridPlagiarismDetector

# 1. Set Browser Tab Title & Favicon
page_icon = "logo.png" if os.path.exists("logo.png") else "🛡️"
st.set_page_config(
    page_title="AI & Plagiarism Detector Suite",
    page_icon=page_icon,
    layout="wide"
)

# 2. Inject Persistent Top-Right Floating Logo
def render_top_right_logo(image_path="logo.png"):
    if os.path.exists(image_path):
        with open(image_path, "rb") as f:
            encoded_img = base64.b64encode(f.read()).decode()
        
        st.markdown(
            f"""
            <style>
            .persistent-top-logo {{
                position: fixed;
                top: 3.4rem;
                right: 1.5rem;
                z-index: 999999;
                width: 52px;
                height: 52px;
                border-radius: 12px;
                box-shadow: 0 4px 14px rgba(0, 0, 0, 0.45);
                border: 1px solid rgba(255, 255, 255, 0.12);
                object-fit: cover;
                background-color: #161b22;
                transition: transform 0.2s ease;
            }}
            .persistent-top-logo:hover {{
                transform: scale(1.06);
            }}
            </style>
            <img src="data:image/png;base64,{encoded_img}" class="persistent-top-logo" alt="Suite Logo">
            """,
            unsafe_allow_html=True
        )

render_top_right_logo("logo.png")
