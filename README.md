# Deep Learning Based Coral Reef Detection and Classification

A project that uses deep learning to identify coral species, check their health and detect coral regions in underwater images.

## About the Project

Coral reefs are important for marine life, but they are increasingly affected by pollution, rising ocean temperatures and coral bleaching. Monitoring them manually can take a lot of time and effort.

This project aims to make coral monitoring easier using deep learning. It combines three models to identify coral species, classify their health and detect coral regions. It also uses Grad-CAM to show which parts of an image influence the model's predictions.

## Features

**Coral Species Classification**

Uses ResNet50 to identify coral species across 14 categories.

**Coral Health Classification**

Uses EfficientNet-B0 to classify corals as healthy or bleached.

**Coral Detection**

Uses YOLO11 to locate coral regions and identify their health conditions.

**Grad-CAM Visualization**

Generates heatmaps to show which parts of an image influence the model's predictions.

**Web Application**

Allows users to upload underwater images and view the results through a simple interface.

## Models and Results

| Model | Purpose | Classes |
|---|---|---|
| ResNet50 | Species classification | 14 categories |
| EfficientNet-B0 | Health classification | Healthy, Bleached |
| YOLO11 | Object detection | Coral Bleaching, Healthy Coral |

### EfficientNet-B0 Results

| Metric | Score |
|---|---:|
| Accuracy | 78.42% |
| Precision | 78.54% |
| Recall | 78.42% |
| F1 Score | 78.33% |

### YOLO11 Results

| Metric | Score |
|---|---:|
| Precision | 73.45% |
| Recall | 59.98% |
| mAP@50 | 68.80% |
| mAP@50-95 | 45.53% |

ResNet50 also showed an improvement of approximately 5% in accuracy compared to the earlier ResNet18 model.

*Note: EfficientNet-B0 results are from testing, while YOLO11 results are from validation.*

## Technologies Used

**Language:** Python

**Deep Learning:** PyTorch, Torchvision, Ultralytics YOLO11

**Image Processing:** OpenCV, Pillow, NumPy, Matplotlib

**Web Development:** Flask, HTML, CSS, JavaScript

**Development Tools:** Google Colab, Visual Studio Code

## Project Structure

```text
C_Reef_Final/
│
├── static/
├── templates/
│
├── app.py
├── infer_health.py
├── infer_species_gradcam.py
├── infer_yolo.py
│
├── best.pt
├── efficientnet_b0_health_finetuned.pth
├── species_model_resnet50_bestest.pt
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Getting Started

### Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/C_Reef_Final.git
cd C_Reef_Final
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it using:

**Windows**
```bash
.venv\Scripts\activate
```

**Linux and macOS**
```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Application

```bash
python app.py
```

Open the address shown in the terminal. It will usually be:

```text
http://127.0.0.1:5000/
```

## Datasets

The project uses separate datasets for each task.

The species classification model uses a coral image dataset with 14 selected categories.

The health classification model uses images of healthy and bleached corals.

The YOLO11 model uses the Classification of Corals dataset, Version 29, from Roboflow.

Please refer to the original dataset sources for their usage terms and licences.

## Future Improvements

Some areas that can be improved include:

1. Improving the accuracy of coral detection and bounding boxes.
2. Adding more coral species and health categories.
3. Testing the models on images from different underwater environments.
4. Supporting real time detection using underwater videos.
5. Improving the web interface and adding more visualisation features.

## Author

**Basil Sunil**

Interested in Deep Learning, Computer Vision and Machine Learning.

## Acknowledgements

Thanks to the researchers and developers who made the datasets, tools and libraries used in this project available.
