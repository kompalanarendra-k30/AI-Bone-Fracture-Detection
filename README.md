# AI-Based Bone Fracture Classification

A learning project that classifies bone X-ray images into the fracture categories represented in the selected dataset, using transfer learning with MobileNetV2 and TensorFlow/Keras.

## Important scope
- This project predicts among the dataset's labelled classes. It does not automatically detect a fracture region or establish a clinical diagnosis.
- The dataset used must contain reliable fracture-subtype labels.
- Do not claim performance figures until you run training and evaluate the held-out test set.
- Medical-image evaluation should ideally split by patient, not randomly by image, to reduce data leakage.

## 1. Dataset setup
Download a permitted bone-fracture classification dataset. Extract it so that each class has its own folder under:

```text
dataset/raw/
  Avulsion/
    image1.jpg
  Comminuted/
    image2.jpg
  Greenstick/
    image3.jpg
```

Folder names become the model's class labels. At least two class folders are required. Keep the dataset out of GitHub; see `.gitignore`.

## 2. Install and prepare
Use Python 3.10 or 3.11 in a virtual environment.

Windows:
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python src/prepare_dataset.py
```

## 3. Train and evaluate
```bash
python train.py
```
The best model, class labels and evaluation report are saved in `models/`. Training may take time and needs sufficient RAM; a GPU is helpful but not mandatory.

## 4. Run the app
```bash
streamlit run app.py
```

## 5. Push to GitHub
Create an empty repository on GitHub, then run from this project folder:
```bash
git init
git add .
git commit -m "Build bone fracture classification project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/AI-Bone-Fracture-Detection.git
git push -u origin main
```
Replace `YOUR-USERNAME` with your GitHub username. Do not commit the dataset, virtual environment, or large model files unless you have checked GitHub's file-size limits and dataset licensing.

## Suggested resume description (only after completing and verifying)
**AI-Based Bone Fracture Classification | Python, TensorFlow/Keras, CNN, OpenCV, Streamlit**
- Built an image-classification pipeline using transfer learning to classify X-ray images into the fracture categories available in a labelled dataset.
- Implemented image preprocessing, model training, validation and held-out test evaluation using TensorFlow/Keras.
- Developed a Streamlit interface to upload X-ray images and display predicted class probabilities.

Add actual test metrics only after running the project. Do not describe this prototype as clinically validated.
