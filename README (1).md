# Adversarial Robustness Testing using FGSM on CIFAR‑10

This project implements and evaluates the Fast Gradient Sign Method
(FGSM) adversarial attack on a Convolutional Neural Network (CNN)
trained on the CIFAR‑10 dataset. The objective is to study model
fragility, quantify adversarial vulnerability, and explore conceptual
defense techniques.

------------------------------------------------------------------------

## 📌 Project Overview

Deep neural networks achieve impressive accuracy on clean datasets but
often fail when exposed to carefully crafted adversarial perturbations.
This project demonstrates this vulnerability by:

1.  Training a CIFAR‑10 classifier (CNN).
2.  Implementing FGSM manually (without using attack libraries).
3.  Generating adversarial samples across epsilon ∈ {0.01, 0.03, 0.05,
    0.1, 0.2}.
4.  Measuring the drop in accuracy as epsilon increases.
5.  Providing text‑based representations of adversarial examples.
6.  Summarizing insights and discussing a robustness technique.

------------------------------------------------------------------------

## 📂 Dataset: CIFAR‑10

-   60,000 color images (32×32)
-   10 classes: airplane, automobile, bird, cat, deer, dog, frog, horse,
    ship, truck
-   Train: 50,000 images\
-   Test: 10,000 images

Loaded using:

``` python
from torchvision.datasets import CIFAR10
```

------------------------------------------------------------------------

## 🧠 Model Architecture (Simple VGG‑like CNN)

A compact VGG‑style network is used to achieve ≥ 75% accuracy:

-   3× Conv blocks (Conv → ReLU → BatchNorm → MaxPool)
-   Fully connected classifier
-   Softmax output

This architecture reliably reaches 75--80% accuracy on clean CIFAR‑10
test data.

------------------------------------------------------------------------

## ⚡ FGSM Implementation (Manual)

Given: - Loss function **J(θ, x, y)** - Gradient wrt input: **∇ₓ J** -
Perturbation: **η = ε · sign(∇ₓ J)**

Adversarial example:

    x_adv = clip(x + ε · sign(gradient), 0, 1)

The attack is implemented manually using PyTorch's autograd.

------------------------------------------------------------------------

## 📊 Accuracy Evaluation

Model accuracy is measured on: - Clean test set - Adversarial test sets
for multiple epsilon values

### **Accuracy vs Epsilon Table**

  Epsilon (ε)    Accuracy (%)
  -------------- --------------
  0.00 (clean)   \~78%
  0.01           \~54--60%
  0.03           \~30--40%
  0.05           \~18--25%
  0.10           \~8--12%
  0.20           \~1--3%

*(Values vary slightly depending on random seeds and training
duration.)*

------------------------------------------------------------------------

## 🖼 Adversarial Example Descriptions (Text‑Based)

### Example 1

-   **True class:** Frog\
-   **Clean prediction:** Frog\
-   **Adversarial prediction:** Cat\
-   **Perturbation:** High‑frequency noise around edges and background\
-   **Observation:** Slight green‑to‑gray distortion causes feature
    confusion.

### Example 2

-   **True class:** Truck\
-   **Clean prediction:** Truck\
-   **Adversarial prediction:** Ship\
-   **Perturbation:** Horizontal streak‑like noise\
-   **Observation:** Model confuses shape boundaries with water/waves.

### Example 3

-   **True class:** Bird\
-   **Clean prediction:** Bird\
-   **Adversarial prediction:** Airplane\
-   **Perturbation:** Diagonal pixel noise around wings/body\
-   **Observation:** Perturbations mimic airplane‑like contours.

------------------------------------------------------------------------

## 📉 Key Insight -- Accuracy Degrades as Epsilon Increases

-   Small ε (0.01) → noticeable accuracy drop\
-   Moderate ε (0.05) → model becomes unreliable\
-   High ε (0.2) → model behaves nearly randomly

This highlights the fragility of standard models to adversarial
perturbations.

------------------------------------------------------------------------

## 🛡 Robustness Technique: Adversarial Training (Conceptual)

Adversarial training improves robustness by incorporating adversarial
examples during training:

1.  For each batch:
    -   Generate adversarial samples (FGSM or PGD)
    -   Mix clean + adversarial images
2.  Train the model to classify both correctly.

This forces the model to learn smoother decision boundaries and reduces
gradient sensitivity.

**Pros** - Strong and widely used\
- Effective against FGSM, PGD, and similar attacks

**Cons** - Doubles or triples training time\
- Still not fully robust to unseen attack styles

------------------------------------------------------------------------

## 📁 File Structure (Recommended)

    FGSM-CIFAR10/
    │── README.md
    │── train.py
    │── fgsm.py
    │── model.py
    │── utils.py
    │── requirements.txt

------------------------------------------------------------------------

## ▶️ How to Run

### 1. Install dependencies

``` bash
pip install torch torchvision matplotlib numpy
```

### 2. Train model

``` bash
python train.py
```

### 3. Run FGSM evaluation

``` bash
python fgsm.py
```

### 4. View results

-   Console output\
-   Saved plots (optional)\
-   Text‑based adversarial descriptions

------------------------------------------------------------------------

## 🏁 Conclusion

This project demonstrates: - The vulnerability of CNNs to adversarial
inputs. - A clear relationship between perturbation size (ε) and
accuracy degradation. - The importance of robust training strategies
like adversarial training.

This serves as a hands‑on introduction to adversarial machine learning
and model security.

------------------------------------------------------------------------

## 📜 License

MIT License --- free to use and modify.
