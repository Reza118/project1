# CIFAR-10 Image Classification with CNN and Transfer Learning

## Project Overview

This project explores image classification using the CIFAR-10 dataset and TensorFlow/Keras.

Two deep learning approaches were implemented and evaluated:

1. **Custom CNN** – a convolutional neural network designed and trained from scratch.
2. **EfficientNetB0** – a transfer learning approach using ImageNet-pretrained weights with a frozen feature extraction backbone and a custom classification head.

A Flask web application was also developed to demonstrate image classification using the trained EfficientNetB0 model.

## Dataset

The project uses the CIFAR-10 dataset, which contains 60,000 RGB images across ten classes.

- 50,000 official training images
- 10,000 test images
- Image dimensions: 32 × 32 × 3
- Number of classes: 10

The training data was divided into training and validation subsets. The official test set was kept separate for final evaluation.

## Models and Results

| Model | Test Accuracy | Test Loss |
|---|---:|---:|
| Custom CNN | 78.34% | 0.6503 |
| EfficientNetB0 | 90.92% | 0.2669 |

EfficientNetB0 improved test accuracy by 12.58 percentage points compared with the custom CNN.

## Error Analysis

Evaluation included classification reports, confusion matrices, and inspection of misclassified samples.

The analysis showed that visually similar categories, particularly cats and dogs, remained challenging. Some incorrect predictions also had high Softmax confidence, demonstrating that confidence scores do not guarantee prediction correctness.

## Flask Web Application

The project includes a Flask application that:

- Accepts an uploaded image.
- Resizes the image to 224 × 224 pixels.
- Uses the trained EfficientNetB0 model for inference.
- Displays the predicted CIFAR-10 class and Softmax confidence.

## Project Structure

```text
project1/
├── best_efficientnetb0.keras
├── app.py
├── requirements.txt
├── README.md
├── templates/
│   └── index.html
├── sample_predictions/
│   ├── individual prediction images
│   └── efficientnetb0_sample_predictions.png
└── notebooks/
    └── project notebook
```

## Installation

Create and activate the Conda environment:

```bash
conda create -n cifar10 python=3.12
conda activate cifar10
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

For the Apple Silicon GPU environment, TensorFlow Metal can be installed with:

```bash
pip install tensorflow==2.18.0 tensorflow-metal==1.2.0
```

## Run the Flask Application

From the project root directory:

```bash
python app.py
```

Open the application in your browser:

```text
http://127.0.0.1:5000
```

Upload an image to obtain a classification result.

## Technologies

- Python 3.12
- TensorFlow 2.18
- Keras
- EfficientNetB0
- Flask
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn

## Notes

The Flask application is a demonstration of the trained model. Since CIFAR-10 consists of small 32 × 32 images, predictions on arbitrary real-world photographs may be less reliable than predictions on images from the original dataset.