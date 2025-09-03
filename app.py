# app.py (Version 2.0 with Explainable AI)

import streamlit as st
import torch
from torchvision import models, transforms
from PIL import Image
import torch.nn as nn
import cv2  # OpenCV for image manipulation
import numpy as np

# --- Import Grad-CAM specific tools ---
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

# --- 1. App Configuration and Title ---

st.set_page_config(
    page_title="Project Spectra-Q",
    page_icon="🤖",
    layout="wide" # Use a wider layout for side-by-side images
)

st.title("Project Spectra-Q 🦾")
st.write(
    "AI-Powered Quality Inspector with **Explainable AI (XAI)**. "
    "Upload a component image, and the AI will not only classify it but also show *why*."
)

# --- 2. Model Loading ---
# This section is the same as before

@st.cache_resource # Cache the model to avoid reloading on every interaction
def load_model():
    model = models.resnet18(weights=None)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 2)
    
    MODEL_PATH = 'spectra_q_model.pth'
    model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device('cpu')))
    model.eval()
    return model

model = load_model()

# --- 3. Image Transformation ---
# Same as before
data_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# --- 4. The User Interface and Prediction Logic ---

uploaded_file = st.file_uploader("Choose an image of an industrial component...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Set up columns for a side-by-side view
    col1, col2 = st.columns(2)

    # Open and display the original image in the first column
    image = Image.open(uploaded_file).convert('RGB')
    
    # We need a version of the image as a NumPy array for visualization later
    rgb_img_for_display = np.array(image.resize((224, 224))) / 255.0

    with col1:
        st.image(rgb_img_for_display, caption='Uploaded Component', use_column_width=True)

    # Preprocess the image for the model
    input_tensor = data_transform(image).unsqueeze(0)

    # --- 5. Make a Prediction (same as before) ---
    with torch.no_grad():
        output = model(input_tensor)
        _, predicted_idx = torch.max(output, 1)
        class_names = ['Defective', 'Perfect']
        prediction = class_names[predicted_idx.item()]

    # Display the result below the first image
    with col1:
        if prediction == 'Perfect':
            st.success(f"**Result: {prediction}** ✔️")
        else:
            st.error(f"**Result: {prediction}** ❌")
            
    # --- 6. Generate and Display the XAI Heatmap ---
    with col2:
        # Define the target layer for Grad-CAM
        target_layers = [model.layer4[-1]]
        
        # Create the Grad-CAM object
        cam = GradCAM(model=model, target_layers=target_layers)
        
        # Define the target for the explanation. We want to explain the model's actual prediction.
        targets = [ClassifierOutputTarget(predicted_idx.item())]
        
        # Generate the heatmap
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
        
        # We only have one image, so get the first CAM
        grayscale_cam = grayscale_cam[0, :]
        
        # Overlay the heatmap on the original image
        visualization = show_cam_on_image(rgb_img_for_display, grayscale_cam, use_rgb=True)
        
        st.image(visualization, caption='XAI Heatmap (Why the AI decided)', use_column_width=True)
        st.info("The **red areas** show what the AI focused on to make its decision.")
    