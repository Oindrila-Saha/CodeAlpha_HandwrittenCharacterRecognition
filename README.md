# Handwritten Digit Recognition Using CNN

## Project Overview
This project is a Handwritten Digit Recognition application developed using Python, TensorFlow, Convolutional Neural Networks (CNN), and Streamlit.

The application recognizes handwritten numerical digits from 0 to 9 by analyzing an uploaded image and predicting the most likely digit.

This project was developed as part of the CodeAlpha Machine Learning Internship.

## Objectives
- Build and train a CNN model for handwritten digit classification.
- Use the MNIST dataset for training and evaluation.
- Develop a simple interactive web application.
- Display the predicted digit and model confidence.

## Technologies Used
- Python
- TensorFlow and Keras
- NumPy
- Matplotlib
- Scikit-learn
- Streamlit
- Pillow

## Dataset
The project uses the MNIST dataset, which contains:
- 60,000 training images.
- 10,000 testing images.
- 28 × 28 grayscale images.
- 10 classes representing digits 0–9.

## CNN Model Architecture
The model contains the following layers:

1. Input layer: 28 × 28 × 1.
2. Convolutional layer: 32 filters with ReLU activation.
3. Max Pooling layer.
4. Convolutional layer: 64 filters with ReLU activation.
5. Max Pooling layer.
6. Flatten layer.
7. Dense layer: 128 neurons with ReLU activation.
8. Dropout layer: 0.3.
9. Output layer: 10 neurons with Softmax activation.

The model is trained using the Adam optimizer and sparse categorical cross-entropy loss.

## Model Evaluation

| Metric | Result |
|---|---:|
| Test Accuracy | 98.86% |
| Test Loss | 0.03544 |

A confusion matrix and classification report were also generated to evaluate model performance.

## Project Structure

```text
CodeAlpha_HandwrittenCharacterRecognition/
│
├── app.py
├── handwritten_digit_model.weights.h5
├── handwritten_digit_model.keras
├── cnn_evaluation_results.csv
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project folder

```bash
cd CodeAlpha_HandwrittenCharacterRecognition
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## How to Use
1. Open the Streamlit application.
2. Upload an image of a handwritten digit.
3. Click the Recognize Digit button.
4. View the predicted digit.
5. Check the model confidence and prediction probabilities.

## Model File
The application loads the trained CNN weights from:

`handwritten_digit_model.weights.h5`

The model architecture is recreated in `app.py` before loading the trained weights.

## Internship
Developed as part of the CodeAlpha Machine Learning Internship.

## Author
Machine Learning Internship Project — CodeAlpha