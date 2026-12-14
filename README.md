# 🐱🐶 Binary Image Classifier: Hands-On Project

A hands-on deep learning project that classifies images into **two classes (cat vs. dog)** using a Convolutional Neural Network (CNN). The same problem is solved in **both TensorFlow/Keras and PyTorch**, so you can compare how each framework handles data loading, model building and training.

---

## 📌 Project Overview

| | TensorFlow / Keras | PyTorch |
|---|---|---|
| **Input size** | 224 × 224 | 128 × 128 |
| **Data loading** | `ImageDataGenerator.flow_from_directory` | `ImageFolder` + `DataLoader` |
| **Augmentation** | None | Random horizontal flip, vertical flip, rotation (±10°) |
| **Architecture** | 3 × (Conv + MaxPool) → Dense(128) → Dense(1) | 2 × (Conv + MaxPool) → Linear(1) |
| **Output activation** | Sigmoid | Sigmoid |
| **Loss** | Binary cross-entropy | `BCELoss` |
| **Optimizer** | Adam (lr = 0.001) | Adam (lr = 0.001) |
| **Batch size / Epochs** | 32 / 10 | 32 / 10 |

---

## 📂 Repository Structure

```
binary_image_classifier_HandsOn_Project_/
│
├── data/
│   └── train/
│       ├── cat/                              # cat images (class 0)
│       └── dog/                              # dog images (class 1)
│
├── image_clkassifier_with_tensorFlow.ipynb   # TensorFlow, step-by-step notebook
├── image_Classifier_with_pytorch.ipynb       # PyTorch, step-by-step notebook
├── tensorFlow_classifier_allsteps.py         # TensorFlow, full pipeline in one script
├── pytorch_classfier_allsteps.py             # PyTorch, full pipeline in one script
└── README.md
```

> Class labels come from the folder names, sorted alphabetically: **0 = cat, 1 = dog**.

---

## 🧠 How It Works

### Data
Images are read straight from `data/train/`, where each sub-folder name becomes the class label.

### TensorFlow / Keras model
```
Conv2D(32) → MaxPool → Conv2D(64) → MaxPool → Conv2D(128) → MaxPool
→ Flatten → Dense(128, ReLU) → Dense(1, Sigmoid)
```

### PyTorch model
```
Conv2d(3→16) → ReLU → MaxPool → Conv2d(16→32) → ReLU → MaxPool
→ Flatten → Linear(32·32·32 → 1) → Sigmoid
```

### Training
Both models are trained for **10 epochs** with the Adam optimizer and a binary cross-entropy loss. In the PyTorch run, the training loss dropped from about **0.70** in epoch 1 to about **0.10** in epoch 10.

---

## 🛠️ Requirements

- Python 3.9+
- TensorFlow
- PyTorch and TorchVision
- Pillow
- Matplotlib
- Jupyter Notebook (optional, for the `.ipynb` files)

```bash
pip install tensorflow torch torchvision pillow matplotlib notebook
```

---

## ▶️ How to Run

**1. Clone the repository**
```bash
git clone https://github.com/FaijAhamed-ML/binary_image_classifier_HandsOn_Project_.git
cd binary_image_classifier_HandsOn_Project_
```

**2. Run the full scripts**
```bash
# TensorFlow version
python tensorFlow_classifier_allsteps.py

# PyTorch version
python pytorch_classfier_allsteps.py
```

**3. Or explore step by step in the notebooks**
```bash
jupyter notebook
```
Then open `image_clkassifier_with_tensorFlow.ipynb` or `image_Classifier_with_pytorch.ipynb`.

> Run all commands from the project root so that the `./data/train` path resolves correctly.

---

## ⚠️ Current Limitations

This is a learning project, so a few things are intentionally simple:

- **No separate test set.** The TensorFlow script validates on the training data, and the PyTorch notebook predicts on one image taken from the training set. The results therefore don't reflect real-world accuracy.
- **Small, basic CNNs** trained from scratch for only 10 epochs.
- **No saved model** or evaluation metrics (accuracy, confusion matrix) yet.

---

## 🚀 Future Improvements

- [ ] Add a proper train / validation / test split
- [ ] Report accuracy, precision, recall and a confusion matrix
- [ ] Plot training and validation curves
- [ ] Add data augmentation to the TensorFlow version
- [ ] Try transfer learning with a pretrained model (e.g. ResNet or MobileNet)
- [ ] Save the trained models and add a script to predict on new images

---

## 📚 What I Learned

- Loading and preprocessing image data from folders
- Building a CNN for binary classification (sigmoid output and binary cross-entropy loss)
- Using data augmentation to make training data more varied
- Implementing the same model in TensorFlow and PyTorch and comparing the two workflows

---

## 👤 Author

**Faij Ahamed**
GitHub: [@FaijAhamed-ML](https://github.com/FaijAhamed-ML)
