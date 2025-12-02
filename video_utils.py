# video_utils.py
import cv2
from PIL import Image

def extract_frames(video_path, count=20):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, total // count)

    frames = []

    for i in range(count):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i * step)
        ret, f = cap.read()
        if not ret:
            break
        f = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        frames.append(Image.fromarray(f))

    cap.release()
    return frames
