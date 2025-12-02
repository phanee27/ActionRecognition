# models.py
import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

# ==========================================================
# CNN + LSTM MODEL (BEST FOR ACTION RECOGNITION)
# ==========================================================

class CNN_LSTM(nn.Module):
    def __init__(self, num_classes, hidden_size=256, num_layers=1):
        super().__init__()

        # 1️⃣ Use pretrained EfficientNet
        base = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.cnn = nn.Sequential(*list(base.children())[:-1])  # remove classifier
        self.feature_dim = 1280  # EfficientNet-B0 last feature layer

        # 2️⃣ LSTM to learn temporal sequence of frames
        self.lstm = nn.LSTM(
            input_size=self.feature_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        # 3️⃣ Final classification
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        # x shape: (batch, seq_len, 3, 224, 224)
        B, T, C, H, W = x.shape
        x = x.view(B*T, C, H, W)

        # CNN → feature extraction
        with torch.no_grad():  # freeze EfficientNet backbone
            feats = self.cnn(x)
            feats = feats.view(B, T, self.feature_dim)

        # LSTM → temporal learning
        out, _ = self.lstm(feats)

        # Last timestep → classifier
        final = out[:, -1, :]
        return self.fc(final)


# ==========================================================
# CNN + LSTM WITH REGULARIZATION (DROPOUT + BATCHNORM)
# ==========================================================

class CNN_LSTM_Regularized(nn.Module):
    def __init__(self, num_classes, hidden_size=256):
        super().__init__()

        # ---------------------------
        # CNN FEATURE EXTRACTOR
        # ---------------------------
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Dropout(0.3)   # CNN regularization
        )

        # final conv output → (B*T, 64, 16, 16)
        self.feature_dim = 64 * 28 * 28

        # ---------------------------
        # LSTM FOR SEQUENCE MODELING
        # ---------------------------
        self.lstm = nn.LSTM(
            input_size=self.feature_dim,
            hidden_size=hidden_size,
            batch_first=True
        )

        # ---------------------------
        # FINAL CLASSIFIER
        # ---------------------------
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.ReLU(),
            nn.Dropout(0.4),   # FC regularization
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        # x shape: (B, T, 3, H, W)
        B, T, C, H, W = x.shape

        # merge batch + timesteps
        x = x.view(B*T, C, H, W)

        # CNN feature extraction
        feats = self.cnn(x)  # (B*T, 64, 16, 16)
        feats = feats.view(B, T, -1)  # (B, T, feature_dim)

        # LSTM learns temporal pattern
        lstm_out, _ = self.lstm(feats)

        # Use last frame output
        final = lstm_out[:, -1, :]

        return self.classifier(final)
