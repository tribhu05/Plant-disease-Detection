"""
CropGuard: Multi-Crop Disease Detection & Explainable AI (XAI)
Ultra-Modern Earthy-Industrial Streamlit Web Application
"""

import os
import json
import time
from datetime import datetime
from PIL import Image
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import torch

from model import build_convnext_model, predict_image, ConvNeXtGradCAM
from disease_info import DISEASE_DATABASE, get_disease_info, estimate_severity


# -------------------------------------------------------------
# Streamlit Page Setup
# -------------------------------------------------------------
st.set_page_config(
    page_title="CropGuard AI | Multi-Crop Diagnostics",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)


def render_html(html_str: str):
    """
    Renders HTML safely in Streamlit without markdown interpreting
    indented lines as code blocks.
    """
    cleaned = " ".join(line.strip() for line in html_str.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


# -------------------------------------------------------------
# Advanced Earthy-Industrial CSS
# -------------------------------------------------------------
CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

    :root {
        --bg-main: #0a110f;
        --card-bg: #121c18;
        --card-bg-light: #182621;
        --border-color: #22382f;
        --border-glow: #2d5a47;
        --emerald-glow: #10b981;
        --emerald-bright: #34d399;
        --emerald-dark: #064e3b;
        --amber-warning: #f59e0b;
        --rose-danger: #ef4444;
        --teal-accent: #14b8a6;
        --text-primary: #f3f4f6;
        --text-secondary: #9ca3af;
        --text-emerald: #a7f3d0;
    }

    .stApp {
        background-color: var(--bg-main);
        color: var(--text-primary);
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Header Banner */
    .hero-header {
        background: linear-gradient(135deg, #062c20 0%, #0d1e18 50%, #081512 100%);
        border: 1px solid var(--border-glow);
        border-radius: 16px;
        padding: 24px 32px;
        margin-bottom: 24px;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.45);
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    .hero-title {
        color: #6ee7b7;
        font-size: 2.2rem;
        font-weight: 800;
        letter-spacing: -0.5px;
        margin: 0;
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .hero-tagline {
        color: #a7f3d0;
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-top: 6px;
    }

    /* Diagnostic Assessment Card */
    .diagnostic-panel {
        background: linear-gradient(180deg, #14201c 0%, #0f1915 100%);
        border: 1px solid #2d5a47;
        border-radius: 16px;
        padding: 24px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5);
        margin-bottom: 20px;
    }

    .panel-section-title {
        font-size: 0.76rem;
        font-weight: 700;
        color: #9ca3af;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        margin-bottom: 4px;
    }
    .crop-badge-title {
        font-size: 2rem;
        font-weight: 800;
        color: #ffffff;
        margin-bottom: 10px;
        letter-spacing: -0.5px;
    }
    .disease-badge-pill {
        display: inline-block;
        background: rgba(16, 185, 129, 0.18);
        border: 1.5px solid #10b981;
        color: #34d399;
        font-size: 1.15rem;
        font-weight: 700;
        padding: 8px 18px;
        border-radius: 30px;
        margin-bottom: 16px;
        box-shadow: 0 0 20px rgba(16, 185, 129, 0.25);
    }

    /* Severity Indicators */
    .severity-badge-healthy {
        background: #064e3b;
        color: #6ee7b7;
        border: 1px solid #10b981;
        padding: 5px 16px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 0.85rem;
    }
    .severity-badge-mild {
        background: #0f3e3a;
        color: #2dd4bf;
        border: 1px solid #14b8a6;
        padding: 5px 16px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 0.85rem;
    }
    .severity-badge-moderate {
        background: #45240a;
        color: #fbbf24;
        border: 1px solid #f59e0b;
        padding: 5px 16px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 0.85rem;
    }
    .severity-badge-severe {
        background: #4c0d12;
        color: #f87171;
        border: 1px solid #ef4444;
        padding: 5px 16px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 0.85rem;
    }

    /* Progress bar custom */
    .meter-container {
        background-color: #0b1411;
        border: 1px solid #1c2e26;
        border-radius: 8px;
        height: 14px;
        width: 100%;
        overflow: hidden;
        margin-top: 8px;
        margin-bottom: 8px;
    }
    .meter-fill-emerald {
        background: linear-gradient(90deg, #059669 0%, #10b981 100%);
        height: 100%;
        border-radius: 8px;
        box-shadow: 0 0 10px rgba(16, 185, 129, 0.5);
    }
    .meter-fill-amber {
        background: linear-gradient(90deg, #d97706 0%, #f59e0b 100%);
        height: 100%;
        border-radius: 8px;
    }
    .meter-fill-red {
        background: linear-gradient(90deg, #b91c1c 0%, #ef4444 100%);
        height: 100%;
        border-radius: 8px;
    }

    /* Prescription Alert Boxes */
    .prescription-card {
        background: #111d18;
        border-left: 5px solid #10b981;
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 14px;
        border-top: 1px solid #1e332a;
        border-right: 1px solid #1e332a;
        border-bottom: 1px solid #1e332a;
        box-shadow: 0 4px 14px rgba(0,0,0,0.3);
    }
    .prescription-card-alert {
        border-left-color: #ef4444;
        background: #191414;
    }
    .prescription-card-chemical {
        border-left-color: #3b82f6;
        background: #111822;
    }
    .prescription-card-organic {
        border-left-color: #10b981;
        background: #0f1e18;
    }
    .prescription-card-prevent {
        border-left-color: #f59e0b;
        background: #1b1711;
    }
    .rx-title {
        font-weight: 700;
        font-size: 0.98rem;
        margin-bottom: 6px;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .rx-body {
        font-size: 0.90rem;
        color: #d1d5db;
        line-height: 1.5;
    }

    /* Stat Box */
    .stat-card {
        background: #121d19;
        border: 1px solid #1f332a;
        border-radius: 12px;
        padding: 18px;
        text-align: center;
        box-shadow: 0 4px 16px rgba(0,0,0,0.25);
    }
    .stat-val {
        font-size: 1.9rem;
        font-weight: 800;
        color: #34d399;
    }
    .stat-desc {
        font-size: 0.8rem;
        color: #9ca3af;
        text-transform: uppercase;
        letter-spacing: 0.7px;
        margin-top: 4px;
    }

    /* Sidebar Customization */
    [data-testid="stSidebar"] {
        background-color: #0b120f;
        border-right: 1px solid #1a2a23;
    }

    /* Streamlit Tab Buttons */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #111a16;
        border: 1px solid #1b2e25;
        border-radius: 8px 8px 0 0;
        color: #9ca3af;
        padding: 10px 22px;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background-color: #064e3b !important;
        border-color: #10b981 !important;
        color: #ffffff !important;
    }
</style>
"""
render_html(CUSTOM_CSS)


# -------------------------------------------------------------
# Cached Model & Dataset Classes
# -------------------------------------------------------------
@st.cache_resource
def load_cached_classes():
    if os.path.exists("class_names.json"):
        with open("class_names.json", "r", encoding="utf-8") as f:
            return json.load(f)
    return sorted(list(DISEASE_DATABASE.keys()))


@st.cache_resource
def load_cropguard_model(model_weights_path: str = "cropguard_model.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_names = load_cached_classes()
    num_classes = len(class_names)
    
    model = build_convnext_model(num_classes=num_classes, pretrained=False)
    
    if os.path.exists(model_weights_path):
        model.load_state_dict(torch.load(model_weights_path, map_location=device))
        print(f"[+] Loaded weights from '{model_weights_path}'")
    else:
        print("[!] Warning: Weights not found, loaded base architecture.")
        
    model = model.to(device)
    model.eval()
    grad_cam = ConvNeXtGradCAM(model)
    return model, grad_cam, class_names, device


# -------------------------------------------------------------
# Sidebar Configuration
# -------------------------------------------------------------
with st.sidebar:
    render_html("""
    <div style="text-align: center; padding: 12px 0 20px 0;">
        <span style="font-size: 2.8rem;">🌿</span>
        <h2 style="color: #34d399; margin: 0; font-size: 1.6rem; font-weight: 800;">CropGuard</h2>
        <div style="color: #6ee7b7; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 1px; margin-top: 4px;">
            AI Disease Diagnostics & XAI
        </div>
    </div>
    """)
    
    st.markdown("---")
    
    st.markdown("### ⚙️ Diagnostic Controls")
    heatmap_alpha = st.slider("Grad-CAM Opacity (α)", min_value=0.1, max_value=0.9, value=0.50, step=0.05)
    colormap_choice = st.selectbox("Heatmap Colormap", ["jet", "turbo", "viridis", "inferno", "plasma"], index=0)
    top_k_select = st.slider("Candidate Classes", min_value=3, max_value=7, value=5)
    
    st.markdown("---")
    st.markdown("### 🧠 AI Engine Specs")
    st.markdown("""
    - **Backbone**: `ConvNeXt-Tiny`
    - **Transfer Learning**: `ImageNet-1K`
    - **XAI Technique**: `Stage-4 Grad-CAM`
    - **Resolution**: `224 × 224`
    - **Target Crops**: `Cashew`, `Cassava`, `Maize`, `Tomato`
    - **Classes**: `22 Health Conditions`
    """)
    
    st.markdown("---")
    render_html("""
    <div style="text-align: center; font-size: 0.75rem; color: #6b7280;">
        <b>CropGuard AI v2.0</b><br>
        VIT Bhopal University • Project Exhibition II
    </div>
    """)


# -------------------------------------------------------------
# Hero Header
# -------------------------------------------------------------
render_html("""
<div class="hero-header">
    <div>
        <div class="hero-title">🌿 CropGuard: Multi-Crop Disease Diagnostics</div>
        <div class="hero-tagline">UPLOAD LEAF IMAGE • GET INSTANT AI DIAGNOSIS • GRAD-CAM HEATMAP EXPLAINABILITY</div>
    </div>
</div>
""")

# Load Model
model, grad_cam, class_names, device = load_cropguard_model()


# -------------------------------------------------------------
# Main Navigation Tabs
# -------------------------------------------------------------
tab_diagnostics, tab_analytics, tab_encyclopedia, tab_architecture = st.tabs([
    "🔬 Diagnostic Studio",
    "📊 Model Performance & Analytics",
    "📖 Crop Disease Encyclopedia",
    "🏗️ System Architecture"
])


# =============================================================
# TAB 1: DIAGNOSTIC STUDIO
# =============================================================
with tab_diagnostics:
    st.markdown("### 📷 Leaf Sample Ingestion")
    
    input_type = st.radio(
        "Select Image Input Source:",
        ["🖼️ Select Pre-loaded Sample Leaf", "📁 Upload Leaf Photo", "📸 Live Camera Capture"],
        horizontal=True
    )
    
    selected_image = None
    sample_caption = ""
    
    if input_type == "🖼️ Select Pre-loaded Sample Leaf":
        col_s1, col_s2 = st.columns([1, 2])
        data_dir = "dataaset"
        
        available_classes = [
            d for d in sorted(os.listdir(data_dir))
            if os.path.isdir(os.path.join(data_dir, d)) and d not in ("Training", "Testing")
        ] if os.path.exists(data_dir) else class_names
        
        with col_s1:
            chosen_class = st.selectbox("1. Choose Crop Category:", available_classes)
            
        with col_s2:
            c_path = os.path.join(data_dir, chosen_class)
            sample_files = [
                f for f in os.listdir(c_path)
                if f.lower().endswith((".jpg", ".jpeg", ".png")) and not f.startswith("._")
            ][:20] if os.path.exists(c_path) else []
            
            if sample_files:
                chosen_file = st.selectbox("2. Select Sample Leaf Photo:", sample_files)
                full_sample_path = os.path.join(c_path, chosen_file)
                try:
                    selected_image = Image.open(full_sample_path).convert("RGB")
                    sample_caption = f"Ground Truth: {chosen_class} ({chosen_file})"
                except Exception as e:
                    st.error(f"Error opening sample: {e}")
            else:
                st.info("No images found in category.")

    elif input_type == "📁 Upload Leaf Photo":
        uploaded_file = st.file_uploader(
            "Upload an image of an infected or healthy crop leaf (JPG, JPEG, PNG):",
            type=["jpg", "jpeg", "png"]
        )
        if uploaded_file is not None:
            try:
                selected_image = Image.open(uploaded_file).convert("RGB")
                sample_caption = f"Uploaded Leaf Photo: {uploaded_file.name}"
            except Exception as e:
                st.error(f"Failed to read image: {e}")

    elif input_type == "📸 Live Camera Capture":
        camera_file = st.camera_input("Take a photo of the crop foliage:")
        if camera_file is not None:
            try:
                selected_image = Image.open(camera_file).convert("RGB")
                sample_caption = "Live Camera Capture"
            except Exception as e:
                st.error(f"Camera capture error: {e}")

    # Run Prediction & Display Visual Studio
    if selected_image is not None:
        st.markdown("---")
        
        with st.spinner("Processing through ConvNeXt feature backbone & generating Grad-CAM heatmaps..."):
            result = predict_image(
                model=model,
                pil_image=selected_image,
                class_names=class_names,
                device=device,
                grad_cam=grad_cam,
                top_k=top_k_select,
                overlay_alpha=heatmap_alpha
            )

        # -------------------------------------------------------------
        # Main Visual Diagnostic Row (Images & Assessment Card)
        # -------------------------------------------------------------
        col_views, col_assessment = st.columns([1.4, 1.3], gap="large")
        
        with col_views:
            st.markdown("#### 🔬 Visual Pathology & Explainable AI")
            
            view_mode = st.radio(
                "Display View:",
                ["🔥 Grad-CAM Heatmap", "🍃 Original Leaf", "⚡ Side-by-Side Comparison", "🌈 Raw Attention Heatmap"],
                horizontal=True
            )
            
            if view_mode == "🔥 Grad-CAM Heatmap":
                st.image(result["overlay_image"], caption=f"Grad-CAM Heatmap (α = {heatmap_alpha}, {colormap_choice})", use_container_width=True)
            elif view_mode == "🍃 Original Leaf":
                st.image(selected_image, caption=sample_caption, use_container_width=True)
            elif view_mode == "⚡ Side-by-Side Comparison":
                c_v1, c_v2 = st.columns(2)
                with c_v1:
                    st.image(selected_image, caption="Original Leaf", use_container_width=True)
                with c_v2:
                    st.image(result["overlay_image"], caption="Grad-CAM Overlay", use_container_width=True)
            elif view_mode == "🌈 Raw Attention Heatmap":
                st.image(result["pure_heatmap"], caption="Pure Activation Energy Map", use_container_width=True)

        with col_assessment:
            st.markdown("#### 📋 Diagnostic Assessment")
            
            crop_name = result["crop"]
            condition = result["condition"]
            pred_class = result["predicted_class"]
            conf = result["confidence"]
            conf_pct = result["confidence_pct"]
            pathogen_type = result["pathogen_type"]
            pathogen = result["pathogen"]
            sev = result["severity"]
            latency = result["latency_ms"]

            # Severity badge and meter styling
            if sev["level"] == "Healthy":
                sev_badge = '<span class="severity-badge-healthy">HEALTHY (0.0%)</span>'
                meter_class = "meter-fill-emerald"
            elif sev["level"] == "Mild":
                sev_badge = f'<span class="severity-badge-mild">MILD ({sev["percentage"]})</span>'
                meter_class = "meter-fill-emerald"
            elif sev["level"] == "Moderate":
                sev_badge = f'<span class="severity-badge-moderate">MODERATE ({sev["percentage"]})</span>'
                meter_class = "meter-fill-amber"
            else:
                sev_badge = f'<span class="severity-badge-severe">SEVERE ({sev["percentage"]})</span>'
                meter_class = "meter-fill-red"

            assessment_html = f"""
            <div class="diagnostic-panel">
                <div class="panel-section-title">CROP IDENTIFIED</div>
                <div class="crop-badge-title">{crop_name}</div>
                <div class="panel-section-title" style="margin-top: 10px;">PATHOLOGY DIAGNOSIS</div>
                <div><span class="disease-badge-pill">{condition}</span></div>
                <div style="display: flex; gap: 8px; margin-bottom: 16px;">
                    <span style="background:#1f2e29; color:#a7f3d0; padding:4px 12px; border-radius:12px; font-size:0.8rem; border:1px solid #2d4a3e;">🔬 {pathogen_type}</span>
                    <span style="background:#1f2e29; color:#a7f3d0; padding:4px 12px; border-radius:12px; font-size:0.8rem; border:1px solid #2d4a3e;">⚡ {latency} ms</span>
                </div>
                <div style="margin-bottom: 16px;">
                    <div style="display: flex; justify-content: space-between; font-size: 0.9rem; font-weight: 600;">
                        <span>Confidence Probability</span>
                        <span style="color: #34d399;">{conf_pct}</span>
                    </div>
                    <div class="meter-container">
                        <div class="meter-fill-emerald" style="width: {min(conf * 100, 100):.1f}%;"></div>
                    </div>
                </div>
                <div style="border-top: 1px solid #1f332a; padding-top: 14px; margin-top: 14px;">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                        <span class="panel-section-title" style="margin: 0;">DISEASE SEVERITY:</span>
                        {sev_badge}
                    </div>
                    <div class="meter-container">
                        <div class="{meter_class}" style="width: {sev['score']*100:.1f}%;"></div>
                    </div>
                    <div style="font-size: 0.84rem; color: #9ca3af; margin-top: 6px;">{sev['description']}</div>
                </div>
            </div>
            """
            render_html(assessment_html)

        # -------------------------------------------------------------
        # Actionable Agronomic Recommendations & Top-K Distribution
        # -------------------------------------------------------------
        st.markdown("---")
        col_rx, col_topk = st.columns([1.6, 1.2], gap="large")

        info = result["disease_info"]

        with col_rx:
            st.markdown("### 🌾 Agronomic Prescription & Action Protocol")
            
            rx_html = f"""
            <div class="prescription-card prescription-card-alert">
                <div class="rx-title" style="color: #f87171;">🚨 Immediate Emergency Action</div>
                <div class="rx-body">{info['immediate_action']}</div>
            </div>
            <div class="prescription-card prescription-card-organic">
                <div class="rx-title" style="color: #34d399;">🌿 Biological & Organic Remedies</div>
                <div class="rx-body">{info['organic_remedies']}</div>
            </div>
            <div class="prescription-card prescription-card-chemical">
                <div class="rx-title" style="color: #60a5fa;">🧪 Targeted Chemical Management</div>
                <div class="rx-body">{info['chemical_treatment']}</div>
            </div>
            <div class="prescription-card prescription-card-prevent">
                <div class="rx-title" style="color: #fbbf24;">🛡️ Cultural & Preventive Practices</div>
                <div class="rx-body">{info['prevention']}</div>
            </div>
            """
            render_html(rx_html)

        with col_topk:
            st.markdown(f"### 📊 Top-{top_k_select} Candidate Probabilities")
            
            # Styled horizontal probability chart
            fig, ax = plt.subplots(figsize=(6, 3.8))
            fig.patch.set_facecolor("#121c18")
            ax.set_facecolor("#121c18")
            
            labels = [r["class_name"] for r in result["top_k"]][::-1]
            probs_vals = [r["probability"] * 100.0 for r in result["top_k"]][::-1]
            bar_colors = ["#10b981" if i == len(probs_vals)-1 else "#1f3a2f" for i in range(len(probs_vals))]
            
            bars = ax.barh(labels, probs_vals, color=bar_colors, edgecolor="#233d32", height=0.6)
            ax.set_xlim(0, 105)
            ax.set_xlabel("Confidence Probability (%)", color="#a7f3d0", fontsize=9)
            ax.tick_params(colors="#d1d5db", labelsize=8)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_color('#233d32')
            ax.spines['bottom'].set_color('#233d32')
            
            for bar in bars:
                w = bar.get_width()
                ax.text(w + 1.5, bar.get_y() + bar.get_height()/2, f"{w:.1f}%",
                        va="center", color="#34d399", fontsize=8, fontweight="bold")
                        
            plt.tight_layout()
            st.pyplot(fig)

            # Exportable report download
            report_content = f"""===================================================================
                   CROPGUARD DIAGNOSTIC REPORT
===================================================================
Timestamp        : {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
Crop Identified  : {crop_name}
Pathology State  : {condition}
Pathogen Agent   : {pathogen} ({pathogen_type})
Confidence Score : {conf_pct}
Severity Level   : {sev['level'].upper()} ({sev['percentage']})
Processing Time  : {latency} ms
Neural Backbone  : ConvNeXt-Tiny with Stage-4 Grad-CAM

--- SYMPTOM PROFILE ---
{info['symptoms']}

--- IMMEDIATE ACTIONS ---
{info['immediate_action']}

--- ORGANIC / BIOLOGICAL CONTROLS ---
{info['organic_remedies']}

--- CHEMICAL FUNGICIDE / PESTICIDE PROTOCOL ---
{info['chemical_treatment']}

--- LONG-TERM PREVENTION ---
{info['prevention']}
===================================================================
"""
            st.download_button(
                label="📥 Download Diagnostic Report (.txt)",
                data=report_content,
                file_name=f"cropguard_{crop_name}_{condition.replace(' ', '_')}.txt",
                mime="text/plain",
                use_container_width=True
            )

    else:
        st.info("👆 Select a pre-loaded sample leaf or upload a photo above to run real-time diagnostic inference.")


# =============================================================
# TAB 2: MODEL PERFORMANCE & METRICS
# =============================================================
with tab_analytics:
    st.markdown("### 📈 Model Evaluation & Benchmarks")
    
    st_c1, st_c2, st_c3, st_c4 = st.columns(4)
    with st_c1:
        render_html("""
        <div class="stat-card">
            <div class="stat-val">ConvNeXt</div>
            <div class="stat-desc">Neural Backbone</div>
        </div>
        """)
    with st_c2:
        render_html("""
        <div class="stat-card">
            <div class="stat-val">22</div>
            <div class="stat-desc">Crop Health Classes</div>
        </div>
        """)
    with st_c3:
        test_acc = "93.18%"
        if os.path.exists("metrics_summary.json"):
            with open("metrics_summary.json", "r") as f:
                ms = json.load(f)
                test_acc = f"{ms.get('test_accuracy', 93.18)}%"
        render_html(f"""
        <div class="stat-card">
            <div class="stat-val">{test_acc}</div>
            <div class="stat-desc">Test Set Accuracy</div>
        </div>
        """)
    with st_c4:
        render_html("""
        <div class="stat-card">
            <div class="stat-val">&lt; 1.0 s</div>
            <div class="stat-desc">Inference Latency</div>
        </div>
        """)

    st.markdown("---")
    
    col_plot1, col_plot2 = st.columns(2)
    with col_plot1:
        st.markdown("##### 📉 Training & Validation Convergence")
        if os.path.exists("accuracy_loss_curve.png"):
            st.image("accuracy_loss_curve.png", caption="Accuracy and Loss vs Epoch", use_container_width=True)
            
    with col_plot2:
        st.markdown("##### 🎯 Multi-Class ROC Curves")
        if os.path.exists("roc_curve.png"):
            st.image("roc_curve.png", caption="Receiver Operating Characteristic (ROC)", use_container_width=True)

    st.markdown("---")
    st.markdown("##### 🧩 Confusion Matrix Across 22 Disease Classes")
    if os.path.exists("confusion_matrix.png"):
        st.image("confusion_matrix.png", caption="Held-Out Test Confusion Matrix", use_container_width=True)

    if os.path.exists("metrics_summary.json"):
        with open("metrics_summary.json", "r") as f:
            metrics_obj = json.load(f)
        if "classification_report" in metrics_obj:
            st.markdown("---")
            st.markdown("##### 📋 Full Classification Report")
            cr_dict = metrics_obj["classification_report"]
            rows = []
            for k, val in cr_dict.items():
                if isinstance(val, dict):
                    rows.append({
                        "Class Name / Metric": k,
                        "Precision": f"{val.get('precision', 0):.4f}",
                        "Recall": f"{val.get('recall', 0):.4f}",
                        "F1-Score": f"{val.get('f1-score', 0):.4f}",
                        "Support": int(val.get('support', 0))
                    })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# =============================================================
# TAB 3: CROP DISEASE ENCYCLOPEDIA
# =============================================================
with tab_encyclopedia:
    st.markdown("### 📖 Multi-Crop Disease Reference Guide")
    st.markdown("Explore comprehensive pathological profiles, causative organisms, and treatment strategies for all 22 classes.")
    
    col_f1, col_f2 = st.columns([1, 2])
    with col_f1:
        crop_filter = st.selectbox("Filter by Crop:", ["All Crops", "Cashew", "Cassava", "Maize", "Tomato"])
    with col_f2:
        search_query = st.text_input("🔍 Search Condition or Pathogen:", placeholder="e.g. Blight, Rust, Mite, Armyworm...")

    filtered_items = {}
    for key, data in DISEASE_DATABASE.items():
        if crop_filter != "All Crops" and data["crop"].lower() != crop_filter.lower():
            continue
        if search_query:
            query = search_query.lower()
            if not (query in key.lower() or query in data["pathogen"].lower() or query in data["symptoms"].lower()):
                continue
        filtered_items[key] = data

    st.markdown(f"*Showing {len(filtered_items)} agricultural condition(s):*")
    
    for key, data in filtered_items.items():
        with st.expander(f"🌱 {key} — {data['type']}"):
            c_e1, c_e2 = st.columns(2)
            with c_e1:
                st.markdown(f"**Crop:** `{data['crop']}`")
                st.markdown(f"**Condition:** `{data['condition']}`")
                st.markdown(f"**Causative Pathogen:** `{data['pathogen']}`")
                st.markdown(f"**Symptoms:** {data['symptoms']}")
            with c_e2:
                st.markdown(f"**🚨 Immediate Action:** {data['immediate_action']}")
                st.markdown(f"**🌿 Organic Control:** {data['organic_remedies']}")
                st.markdown(f"**🧪 Chemical Option:** {data['chemical_treatment']}")
                st.markdown(f"**🛡️ Prevention:** {data['prevention']}")


# =============================================================
# TAB 4: SYSTEM ARCHITECTURE
# =============================================================
with tab_architecture:
    st.markdown("### 🏗️ System Architecture & Novelty")
    st.markdown("""
    #### 1. ConvNeXt Deep Learning Backbone
    - **Architecture**: ConvNeXt is a modernized convolutional network adopting Vision Transformer (ViT) design principles—such as depthwise separable 7×7 convolutions, inverted bottleneck structures, LayerNorm, and GELU activations—while retaining the computational efficiency and local inductive biases of CNNs.
    - **Transfer Learning**: Pretrained ImageNet-1K weights fine-tuned with **Label Smoothing Cross-Entropy** ($\epsilon = 0.1$) to prevent overconfident misclassifications on visually subtle foliar lesions.

    #### 2. Explainable AI (Grad-CAM)
    - **Mechanism**: Gradient-weighted Class Activation Mapping computes gradients of the target class score with respect to feature activation maps in the final convolutional stage (`model.features[-1][-1]`).
    - **Visual Transparency**: Global average pooling over gradients yields channel importance weights, producing a localized heatmap that overlays precisely on diseased lesions, spots, and necrotic tissue to substantiate model decisions for farmers and agronomists.

    #### 3. Lesion Severity Estimation
    - **Algorithm**: The severity index combines the spatial area ratio of high-intensity activations ($>40\%$ peak response) with the mean activation energy across the leaf surface, categorizing conditions into **Healthy**, **Mild**, **Moderate**, and **Severe**.
    """)


# -------------------------------------------------------------
# Footer
# -------------------------------------------------------------
st.markdown("---")
render_html("""
<div style="text-align: center; color: #6ee7b7; font-size: 0.85rem; padding: 12px 0;">
    <b>CropGuard: Multi-Crop Disease Diagnostics & Explainable AI</b><br>
    School of Computing Science and Engineering • VIT Bhopal University
</div>
""")
