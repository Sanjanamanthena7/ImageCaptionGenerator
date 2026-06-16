import streamlit as st
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
import torch

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="AI Image Caption Generator",
    page_icon="📸",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.main-header{
    text-align:center;
    padding:20px;
    border-radius:15px;
    background:#0E1117;
    color:white;
}

.footer{
    text-align:center;
    color:gray;
    margin-top:40px;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# LOAD MODEL
# =====================================================

@st.cache_resource
def load_model():

    processor = BlipProcessor.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    )

    model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    )

    return processor, model


processor, model = load_model()

# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.title("📸 Navigation")

    page = st.radio(
        "Select Section",
        [
            "Home",
            "Project Details",
            "Generate Caption"
        ]
    )

    st.markdown("---")

    st.subheader("🛠 Technology Stack")

    st.markdown("""
- Python
- Streamlit
- Transformers
- BLIP Model
- PyTorch
- Pillow
- Computer Vision
- NLP
""")

    st.markdown("---")

    st.subheader("✨ Features")

    st.markdown("""
✅ Image Upload

✅ AI Caption Generation

✅ Image Analysis

✅ Download Caption

✅ Computer Vision

✅ NLP-Based Description
""")

# =====================================================
# HOME PAGE
# =====================================================

if page == "Home":

    st.markdown("""
    <div class='main-header'>
    <h1>📸 AI Image Caption Generator</h1>
    <p>Computer Vision + Natural Language Processing</p>
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    st.info("""
This project uses Artificial Intelligence to analyze images
and automatically generate meaningful captions.

Simply upload an image and the system will describe
what it sees using Natural Language Generation.
""")

    st.subheader("🎯 Project Objective")

    st.write("""
The objective of this project is to combine Computer Vision
and Natural Language Processing techniques to generate
human-readable captions from images.

The model understands visual content and converts it
into meaningful text descriptions.
""")

    st.subheader("⚙️ Workflow")

    st.markdown("""
```text
Upload Image
      ↓
BLIP Deep Learning Model
      ↓
Feature Extraction
      ↓
Natural Language Generation
      ↓
Caption Output
""")
    
    # =====================================================

# =====================================================
# PROJECT DETAILS PAGE
# =====================================================

elif page == "Project Details":
    st.title("📚 Project Details")

    st.subheader("About BLIP")

    st.write("""
BLIP (Bootstrapping Language Image Pretraining) is a
state-of-the-art model developed for image captioning,
visual question answering, and image-text understanding.
""")

    st.subheader("Modules Used")

    st.code("""

    streamlit
    transformers
    torch
    pillow
    """)

    st.subheader("Applications")

    st.markdown("""
    Social Media Content Generation
    Image Search Systems
    Accessibility Tools
    Automated Photo Tagging
    Smart Surveillance Systems

    Digital Asset Management
    """)

    st.subheader("Expected Output")

    st.success("""
    Example:

    Input Image:
    Dog playing in a park

    Generated Caption:
    'A brown dog running through a grassy field.'
    """)



elif page == "Generate Caption":

    st.markdown("""
    <div class='main-header'>
    <h1>📸 Generate Image Caption</h1>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Upload Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:

        image = Image.open(uploaded_file)

        col1, col2 = st.columns([1,1])

        with col1:

            st.image(
                image,
                caption="Uploaded Image",
                use_container_width=True
            )

        with col2:

            st.subheader("🤖 AI Analysis")

            with st.spinner(
                "Analyzing Image..."
            ):

                inputs = processor(
                    image,
                    return_tensors="pt"
                )

                output = model.generate(
                    **inputs,
                    max_new_tokens=50
                )

                caption = processor.decode(
                    output[0],
                    skip_special_tokens=True
                )

            st.success(
                "Caption Generated Successfully!"
            )

            st.markdown("### 📝 Generated Caption")

            st.info(caption)

            st.markdown("### 📊 Caption Statistics")

            stat1, stat2 = st.columns(2)

            with stat1:

                st.metric(
                    "Word Count",
                    len(caption.split())
                )

            with stat2:

                st.metric(
                    "Character Count",
                    len(caption)
                )

            st.download_button(
                label="📥 Download Caption",
                data=caption,
                file_name="caption.txt"
            )

            st.markdown("---")

            st.subheader("🔍 Image Insights")

            st.write(
                "The AI model analyzed visual objects, scenes, and context from the image and generated a natural language description."
            )
# =====================================================
# FOOTER
# =====================================================

st.markdown("---")

st.markdown("""

<div class='footer'>

📸 AI Image Caption Generator

Computer Vision | NLP | Transformers | Streamlit

</div> """, unsafe_allow_html=True)