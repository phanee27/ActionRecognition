import ssl
ssl._create_default_https_context = ssl._create_unverified_context

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
import json
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from framedataset import VideoFrameDataset
from models import (
    CNN_LSTM,
    CNN_LSTM_Regularized
)

# ================================================================
# HELPER — AUTO-VERSION FILE NAMES IF THEY ALREADY EXIST
# ================================================================
def get_unique_path(path):
    if not os.path.exists(path):
        return path

    base, ext = os.path.splitext(path)
    i = 1
    new_path = f"{base}_{i}{ext}"

    while os.path.exists(new_path):
        i += 1
        new_path = f"{base}_{i}{ext}"

    return new_path


# ================================================================
# TRAINING FUNCTION
# ================================================================
def train_model(model_name="cnn_lstm"):

    # DEVICE
    device = (
        torch.device("mps")
        if torch.backends.mps.is_available()
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    print("🔥 Using Device:", device)

    # CREATE METRICS DIRECTORY
    metrics_dir = "metrics"
    os.makedirs(metrics_dir, exist_ok=True)

    # DATASET
    data_dir = "dataset/UCF101_COPY"

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])
    ])

    full_dataset = VideoFrameDataset(
        root_dir=data_dir,
        frames_per_video=16,
        transform=transform
    )

    # Save class names
    with open("classes.json", "w") as f:
        json.dump(full_dataset.classes, f)

    # Train/Val split
    val_size = int(0.2 * len(full_dataset))
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)

    num_classes = len(full_dataset.classes)

    # ================================================================
    # MODEL SELECTION
    # ================================================================
    if model_name == "cnn_lstm":
        print("📌 Training CNN + LSTM")
        model = CNN_LSTM(num_classes=num_classes)

    elif model_name == "cnn_lstm_reg":
        print("📌 Training Regularized CNN + LSTM")
        model = CNN_LSTM_Regularized(num_classes=num_classes)

    else:
        raise ValueError("❌ Invalid model name! Use cnn_lstm or cnn_lstm_reg")

    model = model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=0.0005)
    criterion = nn.CrossEntropyLoss()

    train_acc_list, val_acc_list = [], []
    train_loss_list, val_loss_list = [], []

    print("🔥 Training Started...")

    # ================================================================
    # TRAINING LOOP
    # ================================================================
    for epoch in range(10):
        model.train()
        total_loss, correct, total = 0, 0, 0

        for seq, labels in train_loader:
            seq, labels = seq.to(device), labels.to(device)

            optimizer.zero_grad()
            out = model(seq)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            _, preds = out.max(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_acc = 100 * correct / total
        train_loss = total_loss / len(train_loader)

        train_acc_list.append(train_acc)
        train_loss_list.append(train_loss)

        # ============================================================
        # VALIDATION
        # ============================================================
        model.eval()
        val_correct, val_total, val_loss_total = 0, 0, 0

        with torch.no_grad():
            for seq, labels in val_loader:
                seq, labels = seq.to(device), labels.to(device)
                out = model(seq)
                loss = criterion(out, labels)

                _, preds = out.max(1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
                val_loss_total += loss.item()

        val_acc = 100 * val_correct / val_total
        val_loss = val_loss_total / len(val_loader)

        val_acc_list.append(val_acc)
        val_loss_list.append(val_loss)

        print(f"Epoch {epoch+1} | Train Acc={train_acc:.2f}% | Val Acc={val_acc:.2f}% | "
              f"Train Loss={train_loss:.4f} | Val Loss={val_loss:.4f}")

    # ================================================================
    # SAVE MODEL
    # ================================================================
    model_file = f"{model_name}.pth"
    torch.save(model.state_dict(), model_file)
    print(f"🎉 Saved model as {model_file}")

    # ================================================================
    # CONFUSION MATRIX
    # ================================================================
    all_preds, all_labels = [], []

    model.eval()
    with torch.no_grad():
        for seq, labels in val_loader:
            seq = seq.to(device)
            out = model(seq)
            _, preds = out.max(1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    cm = confusion_matrix(all_labels, all_preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=full_dataset.classes)
    disp.plot(cmap="Blues", xticks_rotation="vertical")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()

    cm_path = get_unique_path(os.path.join(metrics_dir, f"cm_{model_name}.png"))
    plt.savefig(cm_path)
    plt.show()

    # ACCURACY CURVE
    plt.plot(train_acc_list, label="Train")
    plt.plot(val_acc_list, label="Val")
    plt.legend()
    plt.title(f"Accuracy Curve - {model_name}")

    acc_path = get_unique_path(os.path.join(metrics_dir, f"acc_{model_name}.png"))
    plt.savefig(acc_path)
    plt.show()

    # LOSS CURVE
    plt.plot(train_loss_list, label="Train Loss")
    plt.plot(val_loss_list, label="Val Loss")
    plt.legend()
    plt.title(f"Loss Curve - {model_name}")

    loss_path = get_unique_path(os.path.join(metrics_dir, f"loss_{model_name}.png"))
    plt.savefig(loss_path)
    plt.show()

    print("✅ Training Completed (Metrics saved safely!)")


# ================================================================
# MAIN
# ================================================================
if __name__ == "__main__":
    train_model("cnn_lstm")
    # train_model("cnn_lstm_reg")
