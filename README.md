# AI-Based Bone Fracture Classification Using Deep Learning

## 1. Project Overview

This project focuses on classifying different types of bone fractures from X-ray images using Deep Learning techniques.

The model uses **Convolutional Neural Networks (CNN)** and **MobileNetV2 Transfer Learning** to identify the fracture category from an uploaded X-ray image.

A Streamlit web application provides a simple interface where users can upload an X-ray image and view the predicted fracture category along with prediction confidence.

## 2. Project Objectives

- Build an AI-based image classification model for different fracture categories.
- Apply image preprocessing and data augmentation techniques.
- Use MobileNetV2 transfer learning for image classification.
- Evaluate model performance using classification metrics.
- Develop an interactive web application using Streamlit.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| TensorFlow / Keras | Deep Learning model |
| CNN | Image classification |
| MobileNetV2 | Transfer learning |
| NumPy & Pandas | Data processing |
| Matplotlib | Data visualization |
| Scikit-learn | Model evaluation |
| Streamlit | Web application |
| Pillow (PIL) | Image preprocessing |

## 4. Fracture Categories

The model is designed to classify images into the following 12 categories:

1. Avulsion Fracture
2. Comminuted Fracture
3. Compression-Crush Fracture
4. Fracture Dislocation
5. Greenstick Fracture
6. Hairline Fracture
7. Impacted Fracture
8. Intra-articular Fracture
9. Longitudinal Fracture
10. Oblique Fracture
11. Pathological Fracture
12. Spiral Fracture

## 5. Project Workflow

1. Collect the labelled bone fracture X-ray image dataset.
2. Validate and preprocess images.
3. Split the dataset into training, validation and testing sets.
4. Resize images to 224 × 224 pixels.
5. Train the MobileNetV2-based classification model.
6. Evaluate the trained model.
7. Integrate the model into a Streamlit application.
8. Upload an X-ray image and display the predicted category.

## 6. Project Structure

```text
AI-Bone-Fracture-Detection/
│
├── app.py
├── train.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── src/
│   └── prepare_dataset.py
│
├── dataset/
│   ├── raw/
│   └── split/
│
└── models/
    ├── bone_fracture_model.keras
    └── class_names.json
```

Note: Dataset and trained model files are generated locally and are not necessarily included in this GitHub repository.

## 7. Installation and Setup

### Step 1: Clone the repository

```bash
git clone https://github.com/kompalanarendra-k30/AI-Bone-Fracture-Detection.git
```

### Step 2: Open the project folder

```bash
cd AI-Bone-Fracture-Detection
```

### Step 3: Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 4: Install dependencies

```bash
python -m pip install -r requirements.txt
```

## 8. Dataset Preparation

Place the original dataset inside:

```text
dataset/raw/
```

Each fracture category should have its own folder containing the corresponding images.

Run:

```bash
python src/prepare_dataset.py
```

The script validates images, converts valid images to JPEG format, and creates training, validation and testing folders.

## 9. Model Training

After preparing the dataset, execute:

```bash
python train.py
```

The model is trained using MobileNetV2 transfer learning and saves the trained model and class names in the `models/` directory.

## 10. Run the Web Application

Start the Streamlit application:

```bash
python -m streamlit run app.py
```

Upload a bone X-ray image through the application to view the predicted fracture category and confidence score.

## 11. Model Evaluation

The model evaluation includes:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

Actual evaluation results should be added here after running the model on the held-out test dataset.

## 12. Future Enhancements

- Improve classification performance using larger and more diverse datasets.
- Perform patient-level dataset splitting where patient identifiers are available.
- Experiment with other CNN architectures.
- Add explainable AI techniques such as Grad-CAM.
- Improve the web application interface.
- Evaluate generalization on independent external datasets.

## 13. Disclaimer

This project is developed for educational and research purposes only.

It is an experimental image-classification system and is not a clinically validated medical diagnostic tool. Predictions should not be used for medical decisions or treatment.

## 14. Author

**Narendra K**

GitHub: https://github.com/kompalanarendra-k30

---

If you find this project useful, consider giving the repository a star!
