---
# 📹 Action Recognition using CNN-LSTM  
### 🚀 Deep Learning · Video Classification · UCF101

This project is a complete **human action recognition system** using a hybrid **CNN + LSTM** architecture in PyTorch.  
It supports **any number of UCF101 classes** — simply download the dataset and choose which classes to include.

A **Flask web app** is included for real-time video action prediction.

---

## ⭐ Supported Action Classes

You can use *any* classes from UCF101.  
Example from current config:

```json
["ApplyEyeMakeup", "ApplyLipstick", "Archery", "BabyCrawling", "Basketball", "VolleyballSpiking", "WallPushups"]
````

Update `classes.json` to change them.

---

# 📦 1. Clone the Repository

```bash
git clone https://github.com/phanee27/ActionRecognition
cd ActionRecognition
```

---

# 📁 2. Create the Dataset Folder

The dataset folder is **not included in GitHub**, so you must create it manually:

```bash
mkdir dataset
mkdir dataset/UCF101_COPY
```

---

# 📥 3. Download UCF101 Dataset

Official link:
[https://www.crcv.ucf.edu/research/data-sets/ucf101/](https://www.crcv.ucf.edu/research/data-sets/ucf101/)

Alternative (Kaggle):
[https://www.kaggle.com/datasets/ushaerm/ucf101](https://www.kaggle.com/datasets/ushaerm/ucf101)

Download the dataset → extract only the classes you want → place them into:

```
dataset/UCF101_COPY/
```

Example:

```
dataset/UCF101_COPY/ApplyLipstick
dataset/UCF101_COPY/Archery
dataset/UCF101_COPY/VolleyballSpiking
...
```

---

# 🛠 4. Update Path in train.py

Inside **train.py**, set your dataset path:

```python
DATASET_PATH = "dataset/UCF101_COPY"
```

If you rename the folder, update this path.

---

# 📁 5. Create Remaining Folders

These are gitignored and must be created manually:

```bash
mkdir uploads
mkdir savedmodels
```

---

# 🚀 6. Train the Model

```bash
python train.py
```

This will:

* Preprocess frames
* Train CNN-LSTM
* Save models in `savedmodels/`
* Save metrics in `metrics/`

Generated metrics include:

```
accuracy_curve.png
loss_curve.png
confusion_matrix.png
accuracy_curve_reg.png
loss_curve_reg.png
confusion_matrix_reg.png
```

---

# 🧠 Model Architecture

### 🟦 CNN

Extracts spatial features from frames.

### 🟨 LSTM

Learns temporal motion between frames.

### 🟥 Fully Connected Layer

Predicts action class.

Two models are trained:

* Base CNN-LSTM
* Regularized CNN-LSTM (uses dropout + weight decay)

---

# 🌐 Running the Flask App

```bash
python app.py
```

Then open:

```
http://localhost:5000
```

Upload a video and get a predicted action.

---

# 📊 Evaluation

All results are automatically saved in:

```
metrics/
```

Includes:

* Training accuracy
* Training loss
* Confusion matrix
* Regularized model metrics

---

# 🎯 Features

* Supports **any number of classes**
* CNN-LSTM hybrid model
* Flask web interface for inference
* Training metrics auto-saved
* Clean dataset setup
* Git-ignored heavy folders (dataset, uploads, savedmodels)

---

# 🔮 Future Enhancements

* Add 3D CNNs (I3D, C3D)
* Add Video Transformers
* Deploy app online
* Use optical flow + RGB fusion

---

# 📚 References

* UCF101 Dataset
* PyTorch Docs

