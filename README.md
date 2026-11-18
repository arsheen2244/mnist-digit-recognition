<div align="center">

# ✍️ MNIST Handwritten Digit Recognition

**A compact convolutional neural network that reads handwritten digits (0–9).**
It trains on MNIST in a few minutes on a laptop CPU.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-Sequential-D00000?logo=keras&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557c)

</div>

---

## ✨ Overview

[`hand.py`](hand.py) is a complete pipeline in one script:

- **Loads** the 70,000‑image MNIST dataset (60K train / 10K test, 28×28 grayscale) straight from Keras
- **Normalises** pixels to `[0, 1]` and reshapes them to `(28, 28, 1)`
- **Trains** a 2‑block CNN for 5 epochs with the Adam optimiser
- **Evaluates** test accuracy and **visualises** 10 random predictions next to their true labels
- **Saves** the model to `mnist_digit_recognition_model.h5`, then reloads it to show inference

## 🧠 Model Architecture

```mermaid
flowchart LR
    I["🖼️ Input<br/>28×28×1"] --> C1["Conv2D<br/>32 filters · 3×3 · ReLU"]
    C1 --> P1["MaxPool 2×2"]
    P1 --> C2["Conv2D<br/>64 filters · 3×3 · ReLU"]
    C2 --> P2["MaxPool 2×2"]
    P2 --> F["Flatten"]
    F --> D1["Dense 64 · ReLU"]
    D1 --> O["Dense 10 · Softmax<br/>P(digit = 0…9)"]
```

| Layer | Output shape | Parameters |
|------|:-----------:|----------:|
| Conv2D (32, 3×3) | 26×26×32 | 320 |
| MaxPooling2D | 13×13×32 | 0 |
| Conv2D (64, 3×3) | 11×11×64 | 18,496 |
| MaxPooling2D | 5×5×64 | 0 |
| Flatten | 1,600 | 0 |
| Dense (64) | 64 | 102,464 |
| Dense (10, softmax) | 10 | 650 |
| **Total** | | **≈121.9K** |

**Training setup:** loss `sparse_categorical_crossentropy` · optimiser `adam` · 5 epochs · validated on the test set. A CNN of this size usually reaches about **99% test accuracy** on MNIST. The script prints the exact figure at the end of each run.

## 🔄 Pipeline

```mermaid
flowchart TD
    A[tf.keras.datasets.mnist.load_data] --> B[Scale /255 · reshape to 28×28×1]
    B --> C[model.fit · 5 epochs]
    C --> D[model.evaluate → Test Accuracy]
    D --> E[Plot 10 random predictions vs true labels]
    E --> F[[model.save → .h5]]
    F --> G[load_model → predict a new image]
```

## 🧰 Tech Stack

| Purpose | Tool |
|--------|------|
| Deep learning | TensorFlow 2 / Keras Sequential API |
| Numerics | NumPy |
| Visualisation | Matplotlib |
| Dataset | MNIST (via `tf.keras.datasets`) |

## 🚀 Getting Started

```bash
git clone https://github.com/arsheen2244/mnist-digit-recognition.git
cd mnist-digit-recognition
pip install tensorflow numpy matplotlib
python hand.py
```

The dataset (~11 MB) downloads automatically the first time you run it. Close each prediction window to move to the next one.

## 🗺️ Ideas for Next Steps

- [ ] Add `Dropout` / `BatchNormalization` and data augmentation (rotation, shift)
- [ ] Plot a confusion matrix and the training curves
- [ ] Draw‑a‑digit web demo (Streamlit canvas or TensorFlow.js)
- [ ] Export to the native `.keras` format / TFLite for mobile

---

<div align="center">Built by <a href="https://github.com/arsheen2244">Arsheen Inamdar</a></div>
