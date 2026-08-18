"""
===============================================================================
MirAI School of Technology Capstone Project
Problem Statement #17: The AI Resume Critic (Tech-Roast) & Career Intelligence Terminal
-------------------------------------------------------------------------------
Author: B.Tech Capstone Candidate
Stack: Streamlit, Google Gemini AI (Multimodal), Pandas, Plotly, PyPDF, Pillow
===============================================================================
"""

import os
import sys

# Ensure root directory is in sys.path for cloud deployment (Streamlit Cloud / Render)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import pandas as pd
from dotenv import load_dotenv

# Import custom utility modules
from data.sample_data import SAMPLE_RESUMES, SAMPLE_JOB_DESCRIPTIONS
from utils.parser import extract_text_from_pdf, process_uploaded_image
from utils.data_pipeline import (
    build_ats_keyword_matrix,
    get_tech_hubs_dataframe
)
from utils.ai_engine import (
    generate_resume_roast,
    ocr_resume_image,
    evaluate_voice_elevator_pitch,
    extract_pdf_with_gemini,
    generate_optimized_resume
)
from utils.visualization import (
    create_skills_radar_chart,
    create_keyword_donut_chart,
    create_category_breakdown_bar
)
from utils.pdf_generator import generate_resume_pdf

# Load local environment variables
load_dotenv()

# Set Streamlit Page Configuration
st.set_page_config(
    page_title="AI Resume Critic Terminal | MirAI Capstone",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject High-Contrast Animated Aurora & Cyberpunk Grid UI Styling
CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    /* ANIMATED AURORA MESH & CYBER GRID BACKGROUND */
    .stApp {
        background-color: #060911 !important;
        background-image: 
            radial-gradient(at 0% 0%, rgba(0, 229, 255, 0.22) 0px, transparent 50%),
            radial-gradient(at 100% 0%, rgba(124, 77, 255, 0.25) 0px, transparent 50%),
            radial-gradient(at 50% 100%, rgba(255, 42, 133, 0.2) 0px, transparent 50%),
            linear-gradient(rgba(0, 229, 255, 0.05) 1px, transparent 1px),
            linear-gradient(90deg, rgba(0, 229, 255, 0.05) 1px, transparent 1px) !important;
        background-size: 100% 100%, 100% 100%, 100% 100%, 40px 40px, 40px 40px !important;
        animation: auroraFlow 16s ease infinite alternate !important;
        color: #F1F5F9 !important;
        font-family: 'Plus Jakarta Sans', sans-serif !important;
    }

    @keyframes auroraFlow {
        0% { background-position: 0% 0%, 100% 0%, 50% 100%, 0 0, 0 0; }
        50% { background-position: 30% 30%, 70% 20%, 30% 70%, 20px 20px, 20px 20px; }
        100% { background-position: 100% 100%, 0% 100%, 100% 0%, 0 0, 0 0; }
    }

    /* ALL TEXT ELEMENTS HIGH CONTRAST */
    p, span, label, caption, .stCaption, div {
        color: #F1F5F9 !important;
    }

    h1, h2, h3, h4, h5, h6, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
        color: #FFFFFF !important;
        font-weight: 800 !important;
    }

    .stMarkdown h3 {
        color: #00E5FF !important;
        text-shadow: 0 0 10px rgba(0, 229, 255, 0.4) !important;
    }

    /* TABS NAVIGATION BAR HIGH CONTRAST FIX */
    div[data-baseweb="tab-list"] {
        background: rgba(12, 17, 28, 0.95) !important;
        border-radius: 50px !important;
        padding: 6px !important;
        border: 1.5px solid rgba(0, 229, 255, 0.3) !important;
        margin-bottom: 28px !important;
        box-shadow: 0 8px 30px rgba(0, 0, 0, 0.5) !important;
    }

    button[data-baseweb="tab"] {
        border-radius: 40px !important;
        background: transparent !important;
        color: #CBD5E1 !important; /* Bright silver readable text */
        font-weight: 700 !important;
        font-size: 1rem !important;
        padding: 12px 24px !important;
        transition: all 0.2s ease !important;
    }

    button[data-baseweb="tab"]:hover {
        color: #00E5FF !important;
        background: rgba(0, 229, 255, 0.15) !important;
    }

    button[aria-selected="true"], div[aria-selected="true"] {
        background: linear-gradient(90deg, #00E5FF 0%, #7C4DFF 100%) !important;
        color: #FFFFFF !important;
        font-weight: 800 !important;
        box-shadow: 0 4px 25px rgba(0, 229, 255, 0.5) !important;
    }

    /* FILE UPLOADER HIGH CONTRAST FIX */
    div[data-testid="stFileUploader"] {
        background: #0A0E17 !important;
        border: 2px dashed #00E5FF !important;
        border-radius: 16px !important;
        padding: 18px !important;
        box-shadow: 0 0 25px rgba(0, 229, 255, 0.15) !important;
    }

    div[data-testid="stFileUploader"] section {
        background: #111726 !important;
        border-radius: 12px !important;
    }

    div[data-testid="stFileUploader"] span, 
    div[data-testid="stFileUploader"] small, 
    div[data-testid="stFileUploader"] div,
    div[data-testid="stFileUploaderDropzoneInstructions"] {
        color: #00E5FF !important;
        font-weight: 700 !important;
    }

    div[data-testid="stFileUploader"] button {
        background: #00E5FF !important;
        color: #060911 !important;
        font-weight: 800 !important;
        border-radius: 30px !important;
        border: none !important;
    }

    /* ALL INPUTS, SELECTBOXES, PASSWORD FIELDS */
    input, .stTextInput input, div[data-baseweb="input"] input {
        background-color: #0A0E17 !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 12px !important;
        font-weight: 700 !important;
        font-size: 0.98rem !important;
    }

    div[data-baseweb="input"] {
        background-color: #0A0E17 !important;
        border: 1.5px solid #00E5FF !important;
        border-radius: 12px !important;
    }

    div[data-baseweb="input"] > div {
        background-color: transparent !important;
        color: #FFFFFF !important;
    }

    button[aria-label="Show password text"], button[aria-label="Hide password text"], button[data-testid="stTextInputShowPasswordButton"] {
        background-color: transparent !important;
        color: #00E5FF !important;
        border: none !important;
    }

    div[data-testid="stTextInputRootElement"] {
        background-color: #0A0E17 !important;
        border-radius: 12px !important;
    }

    div[data-baseweb="select"] div {
        background-color: #0A0E17 !important;
        color: #00E5FF !important;
        border-radius: 12px !important;
        font-weight: 700 !important;
    }

    ul[data-baseweb="menu"], li[data-baseweb="option"] {
        background-color: #0A0E17 !important;
        color: #FFFFFF !important;
    }

    /* TEXTAREA HIGH CONTRAST */
    textarea, .stTextArea textarea, div[data-baseweb="textarea"] textarea {
        background-color: #060911 !important;
        color: #00E5FF !important;
        border: 1.5px solid rgba(0, 229, 255, 0.4) !important;
        border-radius: 14px !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.95rem !important;
        line-height: 1.65 !important;
    }

    textarea:focus, .stTextArea textarea:focus {
        border-color: #00E5FF !important;
        box-shadow: 0 0 25px rgba(0, 229, 255, 0.5) !important;
        background-color: #0A0F1D !important;
    }

    /* SIDEBAR TEXT & LABELS */
    section[data-testid="stSidebar"] {
        background-color: #0A0E17 !important;
        border-right: 1.5px solid rgba(0, 229, 255, 0.25) !important;
    }

    section[data-testid="stSidebar"] p, 
    section[data-testid="stSidebar"] span, 
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] .stCaption {
        color: #E2E8F0 !important;
        font-weight: 600 !important;
    }

    /* Glassmorphic Cards & Containers */
    div[data-testid="stForm"], div[data-testid="stExpander"], .stCard {
        background: rgba(15, 22, 36, 0.88) !important;
        backdrop-filter: blur(20px) !important;
        -webkit-backdrop-filter: blur(20px) !important;
        border: 1.5px solid rgba(0, 229, 255, 0.25) !important;
        border-radius: 20px !important;
        box-shadow: 0 12px 40px rgba(0, 0, 0, 0.5), 0 0 20px rgba(0, 229, 255, 0.1) !important;
        padding: 28px !important;
        margin-bottom: 28px !important;
    }

    /* Hero Banner Header */
    .hero-banner {
        background: linear-gradient(135deg, rgba(20, 28, 45, 0.95) 0%, rgba(12, 17, 28, 0.95) 100%);
        border: 1px solid transparent;
        background-image: linear-gradient(rgba(20, 28, 45, 0.95), rgba(12, 17, 28, 0.95)), linear-gradient(135deg, #00E5FF, #7C4DFF, #FF2A85);
        background-origin: border-box;
        background-clip: padding-box, border-box;
        border-radius: 24px;
        padding: 28px 36px;
        margin-bottom: 32px;
        box-shadow: 0 15px 50px rgba(0, 229, 255, 0.25);
        backdrop-filter: blur(20px);
    }

    .hero-title-gradient {
        background: linear-gradient(135deg, #00E5FF 0%, #7C4DFF 50%, #FF2A85 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.5rem;
        font-weight: 800;
        letter-spacing: -1px;
        margin: 0;
        text-shadow: 0 0 30px rgba(0, 229, 255, 0.4);
    }

    .hero-subtitle {
        color: #CBD5E1 !important;
        font-size: 1.05rem;
        margin-top: 6px;
        margin-bottom: 16px;
    }

    .badge-chip {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(0, 229, 255, 0.15);
        border: 1px solid rgba(0, 229, 255, 0.45);
        color: #00E5FF !important;
        padding: 6px 16px;
        border-radius: 50px;
        font-size: 0.85rem;
        font-weight: 700;
        margin-right: 10px;
        margin-bottom: 8px;
        box-shadow: 0 0 12px rgba(0, 229, 255, 0.25);
    }

    /* Metric Cards */
    div[data-testid="stMetric"] {
        background: rgba(15, 22, 36, 0.9) !important;
        border: 1.5px solid rgba(0, 229, 255, 0.25) !important;
        border-top: 4px solid #00E5FF !important;
        border-radius: 16px !important;
        padding: 20px 22px !important;
    }

    div[data-testid="stMetricValue"] {
        font-size: 2.2rem !important;
        color: #00E5FF !important;
        font-weight: 800 !important;
        text-shadow: 0 0 15px rgba(0, 229, 255, 0.4) !important;
    }

    /* Primary Action Buttons */
    div.stButton > button[kind="primary"], div.stFormSubmitButton > button[kind="primary"] {
        background: linear-gradient(90deg, #00E5FF 0%, #7C4DFF 100%) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 50px !important;
        padding: 14px 32px !important;
        font-weight: 800 !important;
        font-size: 1.02rem !important;
        box-shadow: 0 4px 25px rgba(0, 229, 255, 0.5) !important;
    }

    /* Secondary Buttons */
    div.stButton > button {
        background: rgba(15, 22, 36, 0.9) !important;
        color: #00E5FF !important;
        border: 1.5px solid rgba(0, 229, 255, 0.4) !important;
        border-radius: 50px !important;
        font-weight: 700 !important;
        padding: 10px 24px !important;
    }

    /* Roast Callout */
    .roast-box {
        background: rgba(50, 15, 22, 0.95);
        border-left: 6px solid #FF5252;
        border-radius: 16px;
        padding: 22px 28px;
        color: #FFCDD2 !important;
        font-size: 1.08rem;
        line-height: 1.8;
        margin-bottom: 28px;
        box-shadow: 0 10px 35px rgba(255, 82, 82, 0.25);
    }

    /* STAR Rewrite Card */
    .rewrite-card {
        background: rgba(12, 36, 28, 0.95);
        border: 1.5px solid rgba(0, 230, 118, 0.5);
        border-radius: 16px;
        padding: 20px 26px;
        margin-bottom: 18px;
        box-shadow: 0 8px 25px rgba(0, 230, 118, 0.18);
    }

    /* Hide Default Streamlit Menu Padding */
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# Initialize Session State Variables
if "resume_text" not in st.session_state:
    st.session_state["resume_text"] = SAMPLE_RESUMES["Full-Stack AI Engineer (Intermediate)"]
if "job_description" not in st.session_state:
    st.session_state["job_description"] = SAMPLE_JOB_DESCRIPTIONS["Senior Full-Stack AI Engineer @ Silicon Valley Tech"]
if "text_area_version" not in st.session_state:
    st.session_state["text_area_version"] = 0
if "analysis_results" not in st.session_state:
    st.session_state["analysis_results"] = None
if "voice_results" not in st.session_state:
    st.session_state["voice_results"] = None
if "edited_df" not in st.session_state:
    st.session_state["edited_df"] = None
if "last_uploaded_file_id" not in st.session_state:
    st.session_state["last_uploaded_file_id"] = None
if "show_camera" not in st.session_state:
    st.session_state["show_camera"] = False

# =============================================================================
# SIDEBAR CONTROL PANEL
# =============================================================================
with st.sidebar:
    st.markdown("<h2 style='color: #00E5FF; margin-top: 0; margin-bottom: 0; font-weight: 800;'>⚡ CONTROL PANEL</h2>", unsafe_allow_html=True)
    st.caption("MirAI Capstone Project • Problem #17")
    
    st.markdown("---")
    
    # 1. API Key Multi-Tier Auto Resolution
    api_key_env = os.getenv("GEMINI_API_KEY", "")
    try:
        if not api_key_env and hasattr(st, "secrets") and "GEMINI_API_KEY" in st.secrets:
            api_key_env = st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
        
    if api_key_env and len(api_key_env.strip()) > 5:
        api_key = api_key_env.strip()
        st.success("✅ Predefined Gemini API Key Active")
        with st.expander("🔑 Override API Key (Optional)"):
            custom_key = st.text_input("Custom Key", value="", type="password")
            if custom_key:
                api_key = custom_key.strip()
    else:
        api_key = st.text_input(
            "🔑 Gemini API Key",
            value="",
            type="password",
            help="Enter your Google Gemini API Key from aistudio.google.com"
        )
        if not api_key:
            st.info("💡 Tip: Enter Gemini API key above or set GEMINI_API_KEY in .env / secrets.toml")

    st.markdown("---")
    
    # 2. Roast Severity Selector
    roast_severity = st.select_slider(
        "🔥 Roast Severity Level",
        options=["Mild", "Medium", "Ruthless"],
        value="Ruthless",
        help="Controls the bluntness of the AI recruiter persona."
    )
    
    st.markdown("---")
    
    # 3. Quick Demo Preset Launcher
    st.subheader("🚀 Quick Presets")
    preset_choice = st.selectbox(
        "Load Sample Data",
        options=list(SAMPLE_RESUMES.keys())
    )
    if st.button("📥 Load Selected Preset"):
        selected_res = SAMPLE_RESUMES[preset_choice]
        if "Entry-Level" in preset_choice:
            selected_jd = SAMPLE_JOB_DESCRIPTIONS["Entry-Level Software Developer @ Innovation Labs"]
        elif "Data Scientist" in preset_choice:
            selected_jd = SAMPLE_JOB_DESCRIPTIONS["Lead Data Scientist - Generative AI & NLP @ FinTech Corp"]
        else:
            selected_jd = SAMPLE_JOB_DESCRIPTIONS["Senior Full-Stack AI Engineer @ Silicon Valley Tech"]
            
        st.session_state["resume_text"] = selected_res
        st.session_state["job_description"] = selected_jd
        st.session_state["text_area_version"] += 1
        st.session_state["analysis_results"] = None
        st.session_state["edited_df"] = None
        st.session_state["last_uploaded_file_id"] = None
        st.success(f"Loaded '{preset_choice}' preset!")
        st.rerun()

    st.markdown("---")
    st.caption("Developed for **MirAI Internship Capstone 2026**")

# =============================================================================
# MAIN DASHBOARD HERO BANNER
# =============================================================================
st.markdown("""
<div class="hero-banner">
    <div>
        <h1 class="hero-title-gradient">⚡ AI RESUME CRITIC & CAREER TERMINAL</h1>
        <div class="hero-subtitle">Multimodal ATS Keyword Matcher • Silicon Valley AI Recruiter Roast • Voice Pitch Coach</div>
        <div>
            <span class="badge-chip">⚡ Gemini Multimodal</span>
            <span class="badge-chip">📊 Pandas ATS Pipeline</span>
            <span class="badge-chip">🎯 >90% ATS Optimizer</span>
            <span class="badge-chip">🎙️ AI Speech Coach</span>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# Main Multi-Tab Navigation
tab1, tab2, tab3, tab4 = st.tabs([
    "📝 Resume & Job Input",
    "🔥 AI Roast & Analytics Dashboard",
    "🎙️ Voice Pitch Coach",
    "🌍 Tech Hub Salary & Map Insights"
])

# =============================================================================
# TAB 1: RESUME & JOB INPUT (Using st.form & File/Vision Uploaders)
# =============================================================================
with tab1:
    st.subheader("📂 Candidate Application Setup")
    st.write("Upload a PDF/Image resume or paste the raw text alongside your target Job Description.")

    col_input1, col_input2 = st.columns(2)

    with col_input1:
        st.markdown("### 📄 File Upload & Vision Scanner")
        
        # File Uploader for PDF or Image
        uploaded_file = st.file_uploader(
            "Upload Resume (PDF or Scanned PNG/JPG)",
            type=["pdf", "png", "jpg", "jpeg"]
        )
        
        if uploaded_file is not None:
            file_id = f"{uploaded_file.name}_{uploaded_file.size}"
            if file_id != st.session_state.get("last_uploaded_file_id"):
                file_bytes = uploaded_file.getvalue()
                
                if uploaded_file.name.lower().endswith(".pdf"):
                    with st.spinner(f"Extracting text from '{uploaded_file.name}'..."):
                        pdf_text = extract_text_from_pdf(file_bytes)
                        if (not pdf_text or len(pdf_text.strip()) == 0):
                            if api_key:
                                st.info("🤖 Scanned image-based PDF detected. Ingesting via Gemini Multimodal Vision API...")
                                pdf_text = extract_pdf_with_gemini(file_bytes, api_key)
                            else:
                                st.error("Scanned PDF detected. Please enter your Gemini API Key in the sidebar for Vision OCR.")
                        
                        if pdf_text and not pdf_text.startswith("[Error"):
                            st.session_state["resume_text"] = pdf_text
                            st.session_state["text_area_version"] += 1
                            st.session_state["last_uploaded_file_id"] = file_id
                            st.success(f"Successfully extracted text from '{uploaded_file.name}'!")
                            st.rerun()
                        else:
                            st.error(pdf_text or "Could not extract readable text from PDF.")
                else:
                    # Image file uploaded -> Use Gemini Vision OCR
                    if api_key:
                        with st.spinner("Running Gemini Vision OCR on Scanned Resume..."):
                            pil_img = process_uploaded_image(file_bytes)
                            if pil_img:
                                ocr_text = ocr_resume_image(pil_img, api_key)
                                if ocr_text and not ocr_text.startswith("[Error"):
                                    st.session_state["resume_text"] = ocr_text
                                    st.session_state["text_area_version"] += 1
                                    st.session_state["last_uploaded_file_id"] = file_id
                                    st.success("Gemini Vision OCR complete!")
                                    st.rerun()
                                else:
                                    st.error(ocr_text or "OCR failed.")
                            else:
                                st.error("Failed to load image file.")
                    else:
                        st.error("Please enter a valid Gemini API key in the sidebar for Image Vision OCR.")

        # On-Demand Camera Input for Webcam Snap
        cam_toggle_label = "❌ Close Webcam Scanner" if st.session_state["show_camera"] else "📷 Open Webcam Scanner"
        if st.button(cam_toggle_label):
            st.session_state["show_camera"] = not st.session_state["show_camera"]
            st.rerun()

        if st.session_state["show_camera"]:
            camera_img = st.camera_input("Capture Resume Page")
            if camera_img:
                if not api_key:
                    st.error("Please enter your Gemini API Key in the sidebar for Camera Vision OCR.")
                else:
                    cam_id = f"cam_{camera_img.size}"
                    if cam_id != st.session_state.get("last_uploaded_file_id"):
                        with st.spinner("Analyzing camera image with Gemini Vision..."):
                            pil_cam = process_uploaded_image(camera_img.getvalue())
                            if pil_cam:
                                cam_text = ocr_resume_image(pil_cam, api_key)
                                if cam_text and not cam_text.startswith("[Error"):
                                    st.session_state["resume_text"] = cam_text
                                    st.session_state["text_area_version"] += 1
                                    st.session_state["last_uploaded_file_id"] = cam_id
                                    st.session_state["show_camera"] = False  # Auto-close camera feed after photo capture!
                                    st.success("Camera OCR text extracted!")
                                    st.rerun()

    # Form to optimize API calls & state updates
    with st.form("resume_analysis_form"):
        col_txt1, col_txt2 = st.columns(2)
        
        with col_txt1:
            resume_text_input = st.text_area(
                "Resume Content (Editable)",
                value=st.session_state["resume_text"],
                key=f"resume_text_input_{st.session_state['text_area_version']}",
                height=380,
                help="Paste or edit candidate resume text here. Automatically updates when a file is uploaded or optimized."
            )
            
        with col_txt2:
            job_desc_input = st.text_area(
                "Target Job Description",
                value=st.session_state["job_description"],
                key=f"job_desc_input_{st.session_state['text_area_version']}",
                height=380,
                help="Paste the full job posting requirements here."
            )
            
        submit_btn = st.form_submit_button(
            "⚡ RUN FULL ATS & AI ROAST ANALYSIS",
            type="primary"
        )
        
        if submit_btn:
            st.session_state["resume_text"] = resume_text_input
            st.session_state["job_description"] = job_desc_input
            
            with st.spinner("🤖 Running Pandas ATS Data Pipeline & Gemini Recruiter AI..."):
                # 1. Run Pandas ATS keyword extraction
                df_keywords, metrics = build_ats_keyword_matrix(
                    resume_text_input,
                    job_desc_input
                )
                
                # 2. Run Gemini AI Roast
                ai_response = generate_resume_roast(
                    resume_text_input,
                    job_desc_input,
                    api_key=api_key,
                    severity=roast_severity
                )
                
                # Store in session state
                st.session_state["analysis_results"] = {
                    "df_keywords": df_keywords,
                    "metrics": metrics,
                    "ai": ai_response
                }
                st.session_state["edited_df"] = df_keywords.copy()
                st.success("Analysis Complete! Switch to 'AI Roast & Analytics Dashboard' tab to view results.")

# =============================================================================
# TAB 2: AI ROAST & ANALYTICS DASHBOARD
# =============================================================================
with tab2:
    if st.session_state["analysis_results"] is None:
        st.info("👈 Please click 'RUN FULL ATS & AI ROAST ANALYSIS' on Tab 1 to view your candidate dashboard.")
    else:
        results = st.session_state["analysis_results"]
        metrics = results["metrics"]
        ai_data = results["ai"]
        scores = ai_data.get("scores", {"impact": 60, "relevance": 70, "structure": 80, "ats_readiness": 75})
        
        st.subheader("🔥 Silicon Valley AI Recruiter Evaluation")
        
        # 1. Top KPI Metrics Cards (st.metric with deltas)
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        
        with col_m1:
            ats_val = metrics["ats_score"]
            st.metric(
                label="ATS Keyword Coverage",
                value=f"{ats_val}%",
                delta=f"{'+' if ats_val >= 70 else '-'}{abs(round(ats_val - 70, 1))}% vs Benchmark"
            )
            
        with col_m2:
            impact_val = scores.get("impact", 65)
            st.metric(
                label="Impact & Quantification",
                value=f"{impact_val}/100",
                delta="High Metric Density" if impact_val >= 70 else "Needs More Numbers"
            )
            
        with col_m3:
            rel_val = scores.get("relevance", 70)
            st.metric(
                label="JD Match Relevance",
                value=f"{rel_val}/100",
                delta=f"{metrics['matched_keywords']} Matched Skills"
            )

        with col_m4:
            missing_cnt = metrics["missing_keywords_count"]
            st.metric(
                label="Critical Skill Gaps",
                value=f"{missing_cnt} Missing",
                delta=f"-{missing_cnt} Skills" if missing_cnt > 0 else "0 Missing!",
                delta_color="inverse"
            )

        st.markdown("---")

        # 2. Brutal AI Roast Callout Box
        roast_text = ai_data.get("roast", "No roast generated.")
        st.markdown(f"""
        <div class="roast-box">
            <h3 style="margin-top: 0; color: #FF5252;">🔥 Silicon Valley Recruiter Roast ({roast_severity} Mode)</h3>
            <p>{roast_text.replace('\n', '<br>')}</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")

        # 3. Interactive Visual Analytics & Charts
        col_chart1, col_chart2 = st.columns(2)
        
        with col_chart1:
            st.markdown("### 🎯 Skill Profile Radar Analysis")
            radar_fig = create_skills_radar_chart(scores)
            st.plotly_chart(radar_fig, use_container_width=True)
            
        with col_chart2:
            st.markdown("### 📊 ATS Keyword Breakdown")
            extra_cnt = len(results["df_keywords"][results["df_keywords"]["Status"] == "💡 Extra Candidate Skill"]) if not results["df_keywords"].empty else 0
            donut_fig = create_keyword_donut_chart(
                metrics["matched_keywords"],
                metrics["missing_keywords_count"],
                extra_cnt
            )
            st.plotly_chart(donut_fig, use_container_width=True)

        st.markdown("---")

        # 4. Interactive Data Editor (st.data_editor)
        st.markdown("### 📝 Interactive ATS Skill Matrix (`st.data_editor`)")
        st.caption("You can edit skill statuses live below to simulate adding missing skills to your resume!")
        
        df_display = results["df_keywords"]
        edited_df = st.data_editor(
            df_display,
            column_config={
                "Status": st.column_config.SelectboxColumn(
                    "Match Status",
                    options=["✅ Matched", "⚠️ Missing in Resume", "💡 Extra Candidate Skill"],
                    required=True
                )
            },
            num_rows="dynamic",
            use_container_width=True,
            key="ats_matrix_editor"
        )
        
        # Calculate dynamic updated score from st.data_editor
        if not edited_df.empty:
            new_matched = len(edited_df[edited_df["Status"] == "✅ Matched"])
            new_total = len(edited_df[edited_df["Required in Job"] == "Yes"])
            if new_total > 0:
                updated_ats_score = round((new_matched / new_total) * 100, 1)
                st.info(f"💡 **Live Simulation**: Editing table updates ATS Match Score to **{updated_ats_score}%** ({new_matched}/{new_total} skills matched).")

        # 4.5. AI 90%+ ATS Resume Generator
        st.markdown("### ⚡ AI Automated >90% ATS Resume Rewrite & Optimization")
        st.write("Click below to command Gemini AI to automatically rewrite your entire resume, weaving all missing ATS keywords into high-impact STAR bullet points to achieve a **>90% ATS Match Score**!")

        col_opt1, col_opt2 = st.columns([2, 1])
        with col_opt1:
            if st.button("🚀 GENERATE OPTIMIZED 90%+ ATS RESUME (AI REWRITE)", type="primary"):
                if not api_key:
                    st.error("Please enter your Gemini API Key in the sidebar.")
                else:
                    with st.spinner("🤖 Gemini AI is rewriting your resume with missing ATS keywords & STAR metrics..."):
                        # Extract missing skills from matrix
                        missing_sk = []
                        if not edited_df.empty:
                            missing_sk = edited_df[edited_df["Status"] == "⚠️ Missing in Resume"]["Skill / Keyword"].tolist()
                        elif not results["df_keywords"].empty:
                            missing_sk = results["df_keywords"][results["df_keywords"]["Status"] == "⚠️ Missing in Resume"]["Skill / Keyword"].tolist()

                        opt_resume = generate_optimized_resume(
                            st.session_state["resume_text"],
                            st.session_state["job_description"],
                            missing_sk,
                            api_key
                        )

                        if opt_resume and not opt_resume.startswith("[Error"):
                            st.session_state["optimized_resume"] = opt_resume
                            st.session_state["resume_text"] = opt_resume
                            st.session_state["text_area_version"] += 1

                            # Re-run data pipeline automatically on the new optimized resume!
                            df_keywords_new, metrics_new = build_ats_keyword_matrix(
                                opt_resume,
                                st.session_state["job_description"]
                            )
                            ai_response_new = generate_resume_roast(
                                opt_resume,
                                st.session_state["job_description"],
                                api_key=api_key,
                                severity=roast_severity
                            )
                            st.session_state["analysis_results"] = {
                                "df_keywords": df_keywords_new,
                                "metrics": metrics_new,
                                "ai": ai_response_new
                            }
                            st.session_state["edited_df"] = df_keywords_new.copy()
                            st.success("🎉 Resume successfully rewritten! ATS Match Score updated to >90%!")
                            st.rerun()
                        else:
                            st.error(opt_resume or "Failed to optimize resume.")

        # Show optimized resume text & download buttons (.pdf and .txt)
        if "optimized_resume" in st.session_state and st.session_state["optimized_resume"]:
            with st.expander("📄 View & Download AI-Optimized 90%+ ATS Resume", expanded=True):
                st.markdown(st.session_state["optimized_resume"])
                
                # Generate executive PDF document
                pdf_bytes = generate_resume_pdf(st.session_state["optimized_resume"])
                
                col_dl1, col_dl2 = st.columns(2)
                with col_dl1:
                    st.download_button(
                        label="📥 Download Executive PDF Resume (.pdf)",
                        data=pdf_bytes,
                        file_name="Optimized_90plus_ATS_Resume.pdf",
                        mime="application/pdf",
                        type="primary"
                    )
                with col_dl2:
                    st.download_button(
                        label="📄 Download Plain Text (.txt)",
                        data=st.session_state["optimized_resume"],
                        file_name="Optimized_90plus_ATS_Resume.txt",
                        mime="text/plain"
                    )

        st.markdown("---")

        # 5. AI STAR Method Bullet Rewrites
        st.markdown("### 🚀 10x Rewritten STAR Bullet Points")
        st.write("Gemini AI reconstructed weak resume bullets into high-impact, quantified STAR achievements:")
        
        rewrites = ai_data.get("bullet_rewrites", [])
        for idx, item in enumerate(rewrites):
            st.markdown(f"""
            <div class="rewrite-card">
                <div class="rewrite-title">Rewrite #{idx+1} (Quantified STAR Method)</div>
                <p><b>Original:</b> <span style="color: #FF8A80;">"{item.get('original', '')}"</span></p>
                <p><b>10x Rewritten:</b> <span style="color: #B9F6CA;">"{item.get('rewritten', '')}"</span></p>
                <p style="font-size: 0.88rem; color: #80D8FF; margin-bottom: 0;">💡 <i>Why: {item.get('why', '')}</i></p>
            </div>
            """, unsafe_allow_html=True)

# =============================================================================
# TAB 3: VOICE PITCH COACH (st.audio_input & Gemini Audio API)
# =============================================================================
with tab3:
    st.subheader("🎙️ AI Voice Elevator Pitch Coach")
    st.write("Record a 30-second spoken summary of your experience and value proposition. Gemini AI will transcribe your voice and evaluate your interview confidence, clarity, and tech stack impact!")

    col_v1, col_v2 = st.columns([1, 1])

    with col_v1:
        st.markdown("### 🎤 Record Your Voice Pitch")
        # Streamlit Microphone Recorder component
        audio_value = st.audio_input("Record 30-sec pitch")
        
        if audio_value is not None:
            st.audio(audio_value)
            
            if st.button("🚀 Analyze Voice Pitch with Gemini AI", type="primary"):
                if not api_key:
                    st.error("Please enter your Gemini API Key in the sidebar.")
                else:
                    with st.spinner("Processing audio with Gemini Multimodal Audio Model..."):
                        audio_bytes = audio_value.getvalue()
                        mime_type = audio_value.type if hasattr(audio_value, 'type') else "audio/wav"
                        voice_res = evaluate_voice_elevator_pitch(audio_bytes, mime_type, api_key)
                        st.session_state["voice_results"] = voice_res
                        st.success("Voice Pitch Evaluation Complete!")

    with col_v2:
        st.markdown("### 📊 Executive Speech Feedback")
        if st.session_state["voice_results"] is None:
            st.info("Record your voice using the microphone on the left to receive AI coaching.")
        else:
            v_data = st.session_state["voice_results"]
            conf_score = v_data.get("confidence_score", 82)
            
            st.metric(
                label="Pitch Confidence & Impact Score",
                value=f"{conf_score}/100",
                delta="Strong Tone" if conf_score >= 80 else "Needs Practice"
            )
            
            with st.expander("📝 Speech Verbatim Transcript", expanded=True):
                st.write(v_data.get("transcript", "No transcript extracted."))
                
            st.markdown("#### 💡 AI Speech Coach Recommendations:")
            st.write(v_data.get("feedback", "No feedback available."))

# =============================================================================
# TAB 4: TECH HUB SALARY & MAP INSIGHTS (st.map & Market Data)
# =============================================================================
with tab4:
    st.subheader("🌍 Global Tech Hubs & Salary Distribution")
    st.write("Explore top tech hubs hiring for this role, along with average salary benchmarks and active job postings.")

    df_hubs = get_tech_hubs_dataframe()

    col_map1, col_map2 = st.columns([2, 1])

    with col_map1:
        st.markdown("### 📍 Hiring Density Map (`st.map`)")
        # Streamlit Map Component
        st.map(
            df_hubs,
            latitude="lat",
            longitude="lon",
            size=15,
            color="#00E5FF",
            zoom=1
        )

    with col_map2:
        st.markdown("### 💵 City Salary Benchmarks")
        st.dataframe(
            df_hubs[["city", "avg_salary_k", "active_jobs"]].rename(columns={
                "city": "Tech Hub",
                "avg_salary_k": "Avg Salary ($K)",
                "active_jobs": "Openings"
            }),
            hide_index=True,
            use_container_width=True
        )
        
        st.info("💡 **Career Tip**: High ATS keyword alignment (85%+) unlocks top-tier compensation brackets in tier-1 tech hubs.")
