# framedataset.py
import os
import cv2
import torch
from torch.utils.data import Dataset
from PIL import Image

class VideoFrameDataset(Dataset):
    def __init__(self, root_dir, frames_per_video=16, transform=None):
        self.root_dir = root_dir
        self.frames_per_video = frames_per_video
        self.transform = transform

        self.samples = []
        self.classes = []

        # Load classes
        for cls_name in sorted(os.listdir(root_dir)):
            cls_path = os.path.join(root_dir, cls_name)
            if os.path.isdir(cls_path):
                self.classes.append(cls_name)

                # Load only .avi videos
                for vid in os.listdir(cls_path):
                    if vid.lower().endswith(".avi"):
                        self.samples.append((os.path.join(cls_path, vid), cls_name))

    def __len__(self):
        return len(self.samples)

    def extract_frames(self, video_path):
        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step = max(1, total // self.frames_per_video)

        frames = []
        for i in range(self.frames_per_video):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i * step)
            ret, frame = cap.read()
            if not ret: break

            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame)

            if self.transform:
                img = self.transform(img)

            frames.append(img)

        cap.release()

        # Pad if needed
        while len(frames) < self.frames_per_video:
            frames.append(frames[-1])

        return torch.stack(frames)  # shape: (T, C, H, W)

    def __getitem__(self, idx):
        video_path, cls_name = self.samples[idx]
        cls_idx = self.classes.index(cls_name)
        seq = self.extract_frames(video_path)
        return seq, cls_idx
