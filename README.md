
# Deepfake Detection and Classification Using Deep Learning & Explainable AI (XAI)

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?style=for-the-badge)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![Research](https://img.shields.io/badge/Project-Research-blue?style=for-the-badge)

## Project Overview

This repository presents a collaborative Artificial Intelligence and Computer Vision research project conducted at Vellore Institute of Technology (VIT), Chennai, investigating the detection and classification of deepfake and authentic human facial images using five different Deep Learning architectures.

The research explores the application of Convolutional Neural Networks (CNNs), Vision Transformers (ViTs), Transfer Learning, Model Fine-Tuning, Image Processing and Explainable Artificial Intelligence (XAI) to digital media authentication and multimedia forensics.

Five architectures were experimentally implemented and evaluated:

- Xception Network
- Vision Transformer (ViT)
- EfficientNetB0
- MobileNet
- Custom Convolutional Neural Network (CNN)

Additionally, Local Interpretable Model-agnostic Explanations (LIME) was explored with the Xception architecture to investigate the visual regions influencing model predictions.

The project includes five experimental Jupyter Notebooks and a companion 17-page collaborative research manuscript.

---

## Research Motivation

The rapid advancement of generative artificial intelligence and synthetic media technologies has created significant challenges in distinguishing authentic digital content from artificially generated or manipulated media.

Deepfake technologies introduce potential risks associated with:

- Digital misinformation
- Identity impersonation
- Cybersecurity threats
- Multimedia manipulation
- Online fraud
- Digital privacy violations
- Media authenticity and integrity

This research investigates how different deep learning architectures can contribute to identifying manipulated facial imagery while exploring model performance, architectural characteristics and interpretability.

---

## Research Objectives

- Develop experimental binary image classification models for distinguishing real and fake human facial images.
- Compare convolution-based and transformer-based deep learning architectures.
- Investigate transfer learning and model fine-tuning techniques.
- Explore image preprocessing and data augmentation.
- Analyze training and validation performance.
- Evaluate classification accuracy, precision, recall and F1-score where available.
- Investigate model predictions through confusion matrices and visualization techniques.
- Explore Explainable AI through LIME.
- Identify architectural limitations and potential improvements for future research.

---

## Experimental Results

| Model | Validation / Evaluation Accuracy | Separate Test Accuracy |
|---|---:|---:|
| Vision Transformer (ViT) | 99.50% | Not independently established |
| Xception | 89.50% | Not reliably established |
| MobileNet | 80.50% (Peak) | 77.50% |
| EfficientNetB0 | 79.50% | 73.50% |
| Custom CNN | 50.00% | 50.00% |

### Vision Transformer Evaluation

The Vision Transformer experiment recorded the following results:

| Evaluation Metric | Recorded Value |
|---|---:|
| Evaluation Accuracy | 99.50% |
| Macro Precision | 99.50% |
| Macro Recall | 99.50% |
| Macro F1-Score | 99.50% |
| Matthews Correlation Coefficient | 0.990 |
| Evaluation Images | 2,400 |

These results represent historical notebook outputs rather than independently reproduced measurements.

The Vision Transformer experiment used an existing deepfake-specific pretrained checkpoint and a different dataset-splitting methodology. Its evaluation split was also used during model selection. Potential overlap with the pretrained checkpoint's training data has not been ruled out.

Consequently, these results should be interpreted as exploratory experimental findings rather than a standardized head-to-head benchmark or evidence of real-world detection accuracy.

---

## Deep Learning Architectures

### 1. Xception Network

Xception uses depthwise separable convolutions to perform spatial and cross-channel feature extraction.

The experiment explores:

- Pretrained feature extraction
- Transfer learning
- Model fine-tuning
- Binary image classification
- Training and validation performance analysis
- Confusion matrix visualization
- LIME-based Explainable AI

**Recorded validation accuracy: 89.50%.**

Notebook: [Xception and LIME](notebooks/01_xception_lime.ipynb)

### 2. Vision Transformer (ViT)

Vision Transformers represent images as sequences of patches and employ attention mechanisms to capture relationships between different image regions.

The experiment explores:

- Transformer-based image classification
- Hugging Face Transformers
- Pretrained deepfake-detection checkpoints
- Model fine-tuning
- Image classification pipelines
- Prediction score visualization
- Accuracy, precision, recall and F1-score
- Matthews Correlation Coefficient

**Recorded evaluation accuracy: 99.50%.**

Notebook: [Vision Transformer](notebooks/02_vision_transformer.ipynb)

### 3. EfficientNetB0

EfficientNet utilizes a compound scaling approach to balance network depth, width and input resolution.

The experiment explores:

- Pretrained convolutional architectures
- Transfer learning
- Image feature extraction
- Training and validation analysis
- Model evaluation
- Classification performance visualization

**Recorded validation accuracy: 79.50%.**

**Recorded test accuracy: 73.50%.**

Notebook: [EfficientNetB0](notebooks/03_efficientnetb0.ipynb)

### 4. MobileNet

MobileNet employs depthwise separable convolutions and is designed as a comparatively lightweight feature extraction architecture.

The experiment explores:

- MobileNet transfer learning
- Image classification
- Multiple training stages
- Dropout and regularization
- Validation performance
- Confusion matrix analysis

**Peak recorded validation accuracy: 80.50%.**

**Recorded test accuracy: 77.50%.**

Notebook: [MobileNet](notebooks/04_mobilenet.ipynb)

### 5. Custom Convolutional Neural Network

A custom CNN was implemented as an experimental baseline for comparison with pretrained deep learning architectures.

The experiment explores:

- Convolutional layers
- Feature extraction
- Pooling operations
- Neural network classification
- Training behavior
- Classification limitations

**Recorded test accuracy: 50.00%.**

The model demonstrated single-class prediction collapse, highlighting the importance of architecture selection, preprocessing, optimization and reliable evaluation.

Notebook: [Custom CNN](notebooks/05_custom_cnn.ipynb)

---

## Explainable Artificial Intelligence (XAI)

An additional Explainable AI experiment was conducted using Local Interpretable Model-agnostic Explanations (LIME) with the Xception network.

LIME aims to provide local explanations of individual model predictions by investigating how perturbations of different image regions influence classification outputs.

The experiment explores:

- Image segmentation
- Local model interpretation
- Prediction visualization
- Identification of influential image regions
- Transparency in deep learning classification

This implementation represents an exploratory interpretability experiment. Probability formatting and preprocessing require further verification before explanation fidelity can be established.

---

## Experimental Methodology

The research workflow encompasses:

1. Dataset acquisition
2. Image selection and preprocessing
3. Image resizing and normalization
4. Dataset splitting
5. Data augmentation
6. Architecture selection
7. Transfer learning
8. Model training
9. Fine-tuning
10. Classification and evaluation
11. Performance visualization
12. Explainable AI
13. Comparative research analysis

---

## Dataset

The experiments utilize the Deepfake and Real Images dataset available on Kaggle.

Dataset:
https://www.kaggle.com/datasets/manjilkarki/deepfake-and-real-images

### Image Classes

- Real human facial images
- Fake or synthetic human facial images

### Dataset Structure

    Dataset/
    ├── Train/
    │   ├── Fake/
    │   └── Real/
    ├── Validation/
    │   ├── Fake/
    │   └── Real/
    └── Test/
        ├── Fake/
        └── Real/

### Experimental Dataset Configuration

| Split | Images per Class | Total Images |
|---|---:|---:|
| Training | 1,000 | 2,000 |
| Validation | 100 | 200 |
| Testing | 100 | 200 |
| Total | 1,200 | 2,400 |

This reduced dataset configuration was used for the Xception, EfficientNetB0, MobileNet and custom CNN experiments.

The Vision Transformer experiment used a separate configuration involving 6,000 sampled images and a stratified 60/40 training/evaluation split, resulting in 3,600 training images and 2,400 evaluation images.

The original dataset and model weights are not distributed with this repository.

---

## Technologies and Frameworks

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras, PyTorch |
| Computer Vision | OpenCV |
| Transformer Models | Hugging Face Transformers |
| Dataset Processing | Hugging Face Datasets, NumPy, Pandas |
| Machine Learning | Scikit-learn |
| Explainable AI | LIME |
| Data Visualization | Matplotlib, Seaborn |
| Development Environment | Google Colab, Jupyter Notebook |
| Dataset Platform | Kaggle |

---

## Repository Structure

    deepfake-detection-comparative-analysis/
    |
    ├── notebooks/
    │   ├── 01_xception_lime.ipynb
    │   ├── 02_vision_transformer.ipynb
    │   ├── 03_efficientnetb0.ipynb
    │   ├── 04_mobilenet.ipynb
    │   └── 05_custom_cnn.ipynb
    |
    ├── results/
    │   ├── model_metrics.csv
    │   ├── confusion_matrices.csv
    │   └── README.md
    |
    ├── docs/
    │   ├── research_summary.md
    │   └── reproduction.md
    |
    ├── requirements.txt
    ├── CITATION.cff
    ├── .gitignore
    └── README.md

---

## Installation and Usage

### Step 1: Clone the Repository

    git clone https://github.com/YOUR-USERNAME/deepfake-detection-comparative-analysis.git

    cd deepfake-detection-comparative-analysis

Replace YOUR-USERNAME with your GitHub username.

### Step 2: Prepare the Environment

Review the dependency inventory in requirements.txt and the environment-specific instructions in docs/reproduction.md.

Use an isolated Python environment or Google Colab with GPU acceleration.

The dependencies are not a verified version-locked environment. Individual notebooks may require different compatible package versions.

### Step 3: Obtain the Dataset

Download the dataset from Kaggle and extract it into the directory structure expected by the notebooks.

Configure Kaggle authentication privately. Never upload API credentials or authentication tokens to GitHub.

### Step 4: Execute the Notebooks

Open the desired notebook using Jupyter Notebook or Google Colab.

Review the dataset paths, dependency installation cells, preprocessing methods and model configuration before execution.

GPU acceleration is recommended for model training.

---

## Research Manuscript

### Comparative Analysis of The Deepfake Classification Performance on Deepfake and Real Images Dataset Based on Human Faces Using Xception Network, Vision Transformers (ViT), Efficient Network, Mobile Network, and Convolutional Neural Network (CNN) Deep Learning Models

The companion 17-page research manuscript investigates the experimental performance and architectural characteristics of five deep learning models for deepfake image classification.

The manuscript discusses:

- Background and motivation
- Literature survey
- Proposed methodology
- Dataset configuration
- Deep learning architectures
- Training and validation analysis
- Experimental visualizations
- Classification results
- Explainable Artificial Intelligence
- Comparative observations
- Conclusion and future research directions

### Research Authors

- Om Subrato Dey
- Sayandip Chatterjee
- Roshan Naidu
- Devarya Lakhanpal
- Dr. Amutha S

### Institutional Affiliation

School of Computer Science and Engineering
Vellore Institute of Technology (VIT), Chennai, India.

The manuscript's publication status has not been established. Redistribution is subject to appropriate contributor and copyright permissions.

---

## Potential Applications

This research is relevant to the following application domains:

- Deepfake Detection
- Digital Media Authentication
- Multimedia Forensics
- Cybersecurity
- Synthetic Media Classification
- Digital Content Integrity
- Artificial Intelligence Trust and Safety
- Explainable Artificial Intelligence
- Responsible AI Research

These are potential research application areas rather than validated production deployments.

---

## Limitations

- The experiments use reduced dataset configurations.
- Dataset splits and pretrained model configurations differ across architectures.
- Independent external dataset validation has not been established.
- Potential data overlap requires further investigation.
- Some historical evaluation and explainability implementations require correction.
- Computational efficiency has not been established through standardized hardware benchmarks.
- The custom CNN demonstrated single-class prediction collapse.
- The archived notebooks have not been independently retrained following repository preparation.

---

## Future Research Directions

- Standardized and deduplicated dataset splits
- Cross-dataset generalization analysis
- Independent external test-set evaluation
- Ensemble Deep Learning architectures
- Additional Explainable AI techniques such as Grad-CAM and SHAP
- Model compression and optimization
- Inference latency and memory benchmarking
- Video-based deepfake detection
- Adversarial robustness evaluation
- Real-time deployment investigation

---

## Responsible AI Statement

This project is intended for research and educational purposes.

Model predictions should not be interpreted as definitive proof of image authenticity or manipulation. Additional forensic verification and human review are necessary for consequential real-world decisions.

Dataset and pretrained model rights remain with their respective owners.

---

## Citation and Acknowledgements

Please refer to CITATION.cff for the project attribution.

Acknowledgements to all research collaborators, academic contributors and the School of Computer Science and Engineering at VIT Chennai.

---

## License

No open-source license has been assigned pending confirmation of contributor authorization and redistribution rights.

---

**Research Domains:** Artificial Intelligence | Machine Learning | Deep Learning | Computer Vision | Explainable AI | Vision Transformers | Multimedia Forensics | Digital Media Authentication
