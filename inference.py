# inference.py
import torch
import torch.nn.functional as F
from models import CNN_LSTM
from torchvision import transforms
from framedataset import VideoFrameDataset
from video_utils import extract_frames
import json
import numpy as np

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

classes = json.load(open("classes.json"))

model = CNN_LSTM(num_classes=len(classes)).to(device)
model.load_state_dict(torch.load("savedmodels/cnn_lstm_model.pth", map_location=device))
model.eval()

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],
                         [0.229,0.224,0.225])
])

def predict(video_path):
    frames = extract_frames(video_path, count=16)
    frames = [transform(f) for f in frames]
    seq = torch.stack(frames).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = F.softmax(model(seq), 1)[0].cpu().numpy()

    return classes[int(np.argmax(probs))]

if __name__ == "__main__":
    print(f'💭predicted output: {predict('/Users/phanee/Downloads/#Olympic archery.mp4')}')
