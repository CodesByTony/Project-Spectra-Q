# Project Spectra-Q: AI-Powered Quality Inspector
## 📖 Overview

Spectra-Q is an end-to-end deep learning application designed to automate industrial quality control. The system uses a computer vision model to classify components as 'Perfect' or 'Defective'. To build trust and provide actionable insights, the system incorporates **Explainable AI (XAI)** to generate heatmaps that highlight the exact regions of an image that led to the model's decision.

The entire project, from data generation to deployment, was built using a modern, open-source stack.

## ✨ Key Features

- **Synthetic Data Generation:** Leveraged Blender and Python scripting to create a custom dataset of 3D-rendered components, solving the common problem of data scarcity in manufacturing.
- **Deep Learning Model:** A ResNet18 convolutional neural network, fine-tuned on the custom dataset using PyTorch. Achieved **~96% validation accuracy**.
- **Explainable AI (XAI):** Integrated Grad-CAM to produce visual heatmaps, making the model's decisions transparent and interpretable.
- **Interactive Web App:** A user-friendly interface built with Streamlit that allows for easy image uploads and real-time analysis.

## 🛠️ Tech Stack

- **Language:** Python
- **AI/ML Libraries:** PyTorch, Torchvision
- **XAI Library:** `pytorch-grad-cam`
- **Web Framework:** Streamlit
- **Data & Numerics:** OpenCV, Pillow, NumPy
- **Development Environment:** GitHub Codespaces

## 🚀 How to Run

1. Clone the repository: `git clone https://github.com/YourUsername/Project-Spectra-Q.git`
2. Install dependencies: `pip install -r requirements.txt` (You'll need to create this file)
3. Run the Streamlit app: `streamlit run app.py`

---
*This project was developed as a portfolio piece to showcase skills in end-to-end machine learning project development.*