
from pathlib import Path
from io import BytesIO
from datetime import datetime
import inspect

import streamlit as st
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import cv2

from PIL import Image
from torchvision import transforms

from ai_engine.models.mri_classifier import create_model, CLASS_NAMES
from ai_engine.reporting.summary_generator import generate_scan_summary


# =========================================================
# 1. CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

CHECKPOINT_PATH = (
    BASE_DIR / "reports" / "checkpoints" / "best_mri_classifier.pth"
)

METRICS_PATH = (
    BASE_DIR / "reports" / "evaluation" / "classification_report.csv"
)

DEVICE = torch.device("cpu")

torch.set_num_threads(4)

st.set_page_config(
    page_title="NeuroTrace AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 2. UI DESIGN
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #F5F8FC;
}

[data-testid="stSidebar"] {
    background: #101D35;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

[data-testid="stSidebar"] .stRadio label {
    padding: 9px 12px;
    border-radius: 8px;
}

.main-title {
    font-size: 32px;
    font-weight: 800;
    color: #152743;
    margin-bottom: 4px;
}

.subtitle {
    color: #718096;
    font-size: 14px;
    margin-bottom: 25px;
}

.section-title {
    color: #172B4D;
    font-size: 21px;
    font-weight: 700;
    margin-top: 15px;
}

.stat-card {
    background: #FFFFFF;
    border: 1px solid #E5EAF2;
    border-radius: 14px;
    padding: 20px;
    min-height: 115px;
}

.stat-label {
    color: #718096;
    font-size: 13px;
}

.stat-value {
    color: #172B4D;
    font-size: 29px;
    font-weight: 800;
    margin-top: 7px;
}

.content-card {
    background: #FFFFFF;
    border: 1px solid #E5EAF2;
    border-radius: 14px;
    padding: 22px;
    margin-bottom: 18px;
}

div.stButton > button {
    background: #087F8C;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 20px;
    font-weight: 600;
    min-height: 42px;
}

div.stButton > button:hover {
    background: #06636E;
    color: white;
}

.stDownloadButton button {
    border-radius: 9px;
}

.warning-box {
    background: #FFF8E8;
    border: 1px solid #F2D28B;
    border-radius: 10px;
    padding: 14px;
    color: #755414;
    font-size: 13px;
}

.success-box {
    background: #EAF7F3;
    border: 1px solid #B9E4D5;
    border-radius: 10px;
    padding: 14px;
    color: #176B52;
}

.footer {
    text-align: center;
    color: #8995A7;
    font-size: 12px;
    padding: 25px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. MODEL LOADING
# =========================================================

@st.cache_resource
def load_trained_model():

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {CHECKPOINT_PATH}"
        )

    # Support common create_model signatures.
    parameters = inspect.signature(create_model).parameters

    if "num_classes" in parameters:
        model = create_model(num_classes=len(CLASS_NAMES))
    elif "num_class" in parameters:
        model = create_model(num_class=len(CLASS_NAMES))
    else:
        model = create_model()

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    return model


# =========================================================
# 4. IMAGE PREPROCESSING
# =========================================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def preprocess_image(image):

    image = image.convert("RGB")
    tensor = transform(image).unsqueeze(0)

    return tensor.to(DEVICE)


# =========================================================
# 5. MRI PREDICTION
# =========================================================

def predict_mri(model, image):

    image_tensor = preprocess_image(image)

    with torch.no_grad():

        outputs = model(image_tensor)
        probabilities = F.softmax(outputs, dim=1)[0]

    predicted_index = int(torch.argmax(probabilities).item())

    predicted_class = CLASS_NAMES[predicted_index]

    probability_dict = {
        CLASS_NAMES[i]: float(probabilities[i].item())
        for i in range(len(CLASS_NAMES))
    }

    return (
        predicted_class,
        probability_dict,
        image_tensor
    )


# =========================================================
# 6. GRAD-CAM EXPLAINABILITY
# =========================================================

def generate_gradcam(model, image_tensor, target_class):

    activations = []
    gradients = []

    target_layer = model.layer4[-1]

    def forward_hook(module, inputs, output):
        activations.append(output)

    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])

    forward_handle = target_layer.register_forward_hook(
        forward_hook
    )

    backward_handle = target_layer.register_full_backward_hook(
        backward_hook
    )

    try:

        model.zero_grad()

        with torch.enable_grad():

            outputs = model(image_tensor)

            score = outputs[0, target_class]

            score.backward()

        activation = activations[0]
        gradient = gradients[0]

        weights = torch.mean(
            gradient,
            dim=(2, 3),
            keepdim=True
        )

        cam = torch.sum(
            weights * activation,
            dim=1
        )

        cam = F.relu(cam)

        cam = cam[0].detach().cpu().numpy()

        cam = cv2.resize(cam, (224, 224))

        cam = cam - cam.min()

        if cam.max() > 0:
            cam = cam / cam.max()

        return cam

    finally:

        forward_handle.remove()
        backward_handle.remove()


def create_gradcam_overlay(image, cam):

    original = np.array(image.convert("RGB"))

    original = cv2.resize(original, (224, 224))

    heatmap = np.uint8(255 * cam)

    heatmap = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )

    heatmap = cv2.cvtColor(
        heatmap,
        cv2.COLOR_BGR2RGB
    )

    overlay = cv2.addWeighted(
        original,
        0.55,
        heatmap,
        0.45,
        0
    )

    return overlay


# =========================================================
# 7. DOWNLOAD HELPERS
# =========================================================

def image_to_png(image_array):

    image = Image.fromarray(
        np.uint8(image_array)
    )

    buffer = BytesIO()

    image.save(buffer, format="PNG")

    return buffer.getvalue()


def create_report(analysis):

    lines = [
        "NEUROTRACE AI - EXPERIMENTAL MRI REVIEW RECORD",
        "=" * 55,
        "",
        f"Date: {analysis['date']}",
        f"Image: {analysis['filename']}",
        "",
        "AI-ASSISTED RESULT",
        "-" * 30,
        f"Predicted dataset category: {analysis['predicted_class']}",
        f"Model score: {analysis['confidence']:.2f}%",
        "",
        "CATEGORY SCORES",
    ]

    for name, score in analysis["probabilities"].items():
        lines.append(f"{name}: {score * 100:.2f}%")

    lines.extend([
        "",
        "EDUCATIONAL SUMMARY",
        "-" * 30,
        str(analysis["summary"]),
        "",
        "HUMAN REVIEW",
        "-" * 30,
        f"Status: {analysis.get('status', 'Pending')}",
        f"Notes: {analysis.get('notes', '')}",
        "",
        "IMPORTANT SAFETY NOTICE",
        "-" * 30,
        "This is an experimental research prototype.",
        "It is not clinically validated and does not provide",
        "an autonomous diagnosis or replace radiologist review.",
        "Model scores are not patient-level disease probabilities.",
        "Grad-CAM is an influence visualization, not proof of a lesion."
    ])

    return "\n".join(lines)


# =========================================================
# 8. SESSION STATE
# =========================================================

if "analysis" not in st.session_state:
    st.session_state.analysis = None

if "scan_history" not in st.session_state:
    st.session_state.scan_history = []

if "review_status" not in st.session_state:
    st.session_state.review_status = "Pending"

if "review_notes" not in st.session_state:
    st.session_state.review_notes = ""


# =========================================================
# 9. SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:

    st.markdown("# 🧠 NeuroTrace AI")

    st.caption("Evidence-Driven MRI Review Assistant")

    st.markdown("---")

    page = st.radio(
        "WORKSPACE",
        [
            "Dashboard",
            "New MRI Scan",
            "Scan Reports",
            "Review Workspace",
            "Research & Evaluation"
        ],
        key="page_selection"
    )

    st.markdown("---")

    st.markdown(
        "**Experimental Research Prototype**"
    )

    st.caption(
        "AI-assisted MRI review with human oversight."
    )


# =========================================================
# 10. PAGE HEADER
# =========================================================

def page_header(title, description):

    st.markdown(
        f'<div class="main-title">{title}</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<div class="subtitle">{description}</div>',
        unsafe_allow_html=True
    )


# =========================================================
# 11. DASHBOARD
# =========================================================

if page == "Dashboard":

    page_header(
        "Dashboard",
        "Welcome to your NeuroTrace AI review workspace."
    )

    total_scans = len(st.session_state.scan_history)

    pending = sum(
        1 for scan in st.session_state.scan_history
        if scan.get("status", "Pending") == "Pending"
    )

    completed = sum(
        1 for scan in st.session_state.scan_history
        if scan.get("status") == "Completed"
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-label">Total scans analyzed</div>
            <div class="stat-value">{total_scans}</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-label">Pending reviews</div>
            <div class="stat-value">{pending}</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:

        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-label">Completed reviews</div>
            <div class="stat-value">{completed}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Start a new analysis</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Upload a brain MRI image to generate an experimental "
        "AI-assisted classification and evidence visualization."
    )

    if st.button("＋  Start New MRI Scan"):

        st.session_state["page_selection"] = "New MRI Scan"
        st.rerun()

    st.markdown(
        '<div class="section-title">Recent activity</div>',
        unsafe_allow_html=True
    )

    if st.session_state.scan_history:

        history_df = pd.DataFrame([
            {
                "Date": scan["date"],
                "Image": scan["filename"],
                "Predicted category": scan["predicted_class"],
                "Model score": f"{scan['confidence']:.2f}%",
                "Review status": scan.get("status", "Pending")
            }
            for scan in st.session_state.scan_history[-5:][::-1]
        ])

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("No scans have been analyzed in this session yet.")

    st.markdown("""
    <div class="warning-box">
        <b>Research use only:</b> NeuroTrace AI is an experimental
        prototype. All results require qualified human review.
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 12. NEW MRI SCAN
# =========================================================

elif page == "New MRI Scan":

    page_header(
        "New MRI Scan",
        "Upload an MRI image and review the experimental AI output."
    )

    left, right = st.columns([1.1, 0.9], gap="large")

    with left:

        st.markdown(
            '<div class="section-title">Upload MRI image</div>',
            unsafe_allow_html=True
        )

        uploaded_file = st.file_uploader(
            "Choose an MRI image",
            type=["jpg", "jpeg", "png"],
            help="Supported formats: JPG, JPEG and PNG."
        )

        if uploaded_file:

            image = Image.open(uploaded_file).convert("RGB")

            st.image(
                image,
                caption="Uploaded MRI image",
                use_container_width=True
            )

            analyze_button = st.button(
                "Analyze MRI Image",
                use_container_width=True
            )

            if analyze_button:

                try:

                    with st.spinner(
                        "Analyzing MRI image..."
                    ):

                        model = load_trained_model()

                        predicted_class, probabilities, image_tensor = (
                            predict_mri(model, image)
                        )

                        target_index = CLASS_NAMES.index(
                            predicted_class
                        )

                        cam = generate_gradcam(
                            model,
                            image_tensor,
                            target_index
                        )

                        overlay = create_gradcam_overlay(
                            image,
                            cam
                        )

                        confidence = (
                            probabilities[predicted_class] * 100
                        )

                        summary = generate_scan_summary(
                            predicted_class,
                            probabilities
                        )

                        analysis = {
                            "filename": uploaded_file.name,
                            "date": datetime.now().strftime(
                                "%Y-%m-%d %H:%M"
                            ),
                            "predicted_class": predicted_class,
                            "confidence": confidence,
                            "probabilities": probabilities,
                            "overlay": overlay,
                            "summary": summary,
                            "status": "Pending",
                            "notes": ""
                        }

                        st.session_state.analysis = analysis

                        st.session_state.scan_history.append(
                            analysis.copy()
                        )

                    st.success("Analysis completed.")

                except Exception as error:

                    st.error(
                        f"Analysis failed: {error}"
                    )

    with right:

        st.markdown(
            '<div class="section-title">Analysis overview</div>',
            unsafe_allow_html=True
        )

        if st.session_state.analysis:

            result = st.session_state.analysis

            st.markdown(
                '<div class="content-card">',
                unsafe_allow_html=True
            )

            st.caption("AI-ASSISTED PREDICTED CATEGORY")

            st.markdown(
                f"### {result['predicted_class'].replace('_', ' ').title()}"
            )

            st.metric(
                "Model score",
                f"{result['confidence']:.2f}%"
            )

            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown(
                '<div class="section-title">Category scores</div>',
                unsafe_allow_html=True
            )

            scores_df = pd.DataFrame({
                "Category": list(result["probabilities"].keys()),
                "Score": [
                    value * 100
                    for value in result["probabilities"].values()
                ]
            })

            st.bar_chart(
                scores_df.set_index("Category")
            )

        else:

            st.info(
                "Upload an MRI image and select Analyze MRI Image "
                "to see the results here."
            )

    if st.session_state.analysis:

        result = st.session_state.analysis

        st.markdown("---")

        st.markdown(
            '<div class="section-title">Evidence visualization</div>',
            unsafe_allow_html=True
        )

        st.write(
            "Grad-CAM visualization showing regions that influenced "
            "the model's classification."
        )

        st.image(
            result["overlay"],
            caption="Grad-CAM influence visualization",
            use_container_width=True
        )

        st.download_button(
            "Download Grad-CAM image",
            data=image_to_png(result["overlay"]),
            file_name="neurotrace_gradcam.png",
            mime="image/png"
        )

        st.markdown(
            '<div class="section-title">Educational summary</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="content-card">',
            unsafe_allow_html=True
        )

        st.write(result["summary"])

        st.markdown("</div>", unsafe_allow_html=True)

        st.download_button(
            "Download analysis report",
            data=create_report(result),
            file_name="neurotrace_analysis_report.txt",
            mime="text/plain"
        )

        st.markdown("""
        <div class="warning-box">
            <b>Important:</b> The predicted category is a model output
            based on the dataset classes. It is not a medical diagnosis.
            A high model score does not mean that a patient has a
            corresponding disease. Grad-CAM does not prove or segment
            a lesion.
        </div>
        """, unsafe_allow_html=True)


# =========================================================
# 13. SCAN REPORTS
# =========================================================

elif page == "Scan Reports":

    page_header(
        "Scan Reports",
        "Review the analyses created during this application session."
    )

    history = st.session_state.scan_history

    if history:

        report_rows = []

        for scan in history:

            report_rows.append({
                "Date": scan["date"],
                "Image": scan["filename"],
                "Predicted category": scan["predicted_class"],
                "Model score": round(scan["confidence"], 2),
                "Review status": scan.get("status", "Pending")
            })

        df = pd.DataFrame(report_rows)

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        csv_data = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download scan history CSV",
            data=csv_data,
            file_name="neurotrace_scan_history.csv",
            mime="text/csv"
        )

    else:

        st.info(
            "No scan reports are available. Analyze an MRI image first."
        )


# =========================================================
# 14. REVIEW WORKSPACE
# =========================================================

elif page == "Review Workspace":

    page_header(
        "Review Workspace",
        "Human review and documentation of experimental AI outputs."
    )

    if st.session_state.analysis:

        result = st.session_state.analysis

        st.markdown(
            '<div class="content-card">',
            unsafe_allow_html=True
        )

        st.caption("EXPERIMENTAL AI OUTPUT")

        st.subheader(
            result["predicted_class"].replace("_", " ").title()
        )

        st.write(
            f"Model score: {result['confidence']:.2f}%"
        )

        st.write(
            f"Image: {result['filename']}"
        )

        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("### Human review")

        status = st.selectbox(
            "Review status",
            [
                "Pending",
                "In Review",
                "Completed"
            ],
            index=[
                "Pending",
                "In Review",
                "Completed"
            ].index(
                st.session_state.review_status
            )
        )

        notes = st.text_area(
            "Reviewer notes",
            value=st.session_state.review_notes,
            height=150,
            placeholder="Enter observations or review notes..."
        )

        if st.button("Save review record"):

            st.session_state.review_status = status
            st.session_state.review_notes = notes

            result["status"] = status
            result["notes"] = notes

            if st.session_state.scan_history:
                st.session_state.scan_history[-1].update({
                    "status": status,
                    "notes": notes
                })

            st.success("Review record saved for this session.")

        st.download_button(
            "Download review record",
            data=create_report(result),
            file_name="neurotrace_review_record.txt",
            mime="text/plain"
        )

    else:

        st.info(
            "Analyze an MRI image first to open its review workspace."
        )


# =========================================================
# 15. RESEARCH & EVALUATION
# =========================================================

elif page == "Research & Evaluation":

    page_header(
        "Research & Evaluation",
        "Model performance, evaluation results and technical details."
    )

    st.markdown(
        '<div class="section-title">Model performance</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Test accuracy", "90.09%")

    with col2:
        st.metric("Validation accuracy", "91.81%")

    with col3:
        st.metric("Test images", "858")

    st.markdown("---")

    st.markdown("### Classification report")

    if METRICS_PATH.exists():

        metrics = pd.read_csv(METRICS_PATH)

        st.dataframe(
            metrics,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.warning(
            "Classification report CSV was not found."
        )

    st.markdown("### Model information")

    model_info = {
        "Architecture": "ResNet18",
        "Framework": "PyTorch",
        "Input image size": "224 × 224",
        "Number of categories": len(CLASS_NAMES),
        "Execution device": str(DEVICE).upper(),
        "Dataset classes": ", ".join(CLASS_NAMES)
    }

    st.table(
        pd.DataFrame(
            list(model_info.items()),
            columns=["Property", "Value"]
        )
    )

    st.markdown("### Dataset limitations")

    st.write("""
    - The dataset contains four image categories.
    - The test set contains 858 images.
    - Exact duplicate images were kept within individual splits.
    - Patient-level separation could not be verified.
    - Visual similarity and possible patient overlap remain limitations.
    - Meningioma was the weakest-performing category in the current evaluation.
    """)

    st.markdown("### Responsible AI and limitations")

    st.markdown("""
    - This project is an experimental research prototype.
    - It is not clinically validated.
    - It must not be used for autonomous diagnosis.
    - Model scores are not calibrated patient-level disease probabilities.
    - Grad-CAM visualizes model influence; it does not prove lesion location.
    - Qualified radiologist review is essential.
    """)


# =========================================================
# 16. FOOTER
# =========================================================

st.markdown("---")

st.markdown("""
<div class="footer">
    NeuroTrace AI | Mars Shot X Hackathon<br>
    Evidence-Driven Brain MRI Review Assistant<br>
    Experimental Research Prototype
</div>
""", unsafe_allow_html=True)
