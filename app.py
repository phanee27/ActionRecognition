import os
from flask import Flask, request, render_template_string, send_from_directory
import torch
from torchvision import transforms
import torch.nn.functional as F
import numpy as np
from models import CNN_LSTM, CNN_LSTM_Regularized
from video_utils import extract_frames
import json
from werkzeug.utils import secure_filename

# ===========================================================
# DEVICE
# ===========================================================
device = torch.device("mps" if torch.backends.mps.is_available()
                      else "cuda" if torch.cuda.is_available()
                      else "cpu")

# ===========================================================
# LOAD CLASSES
# ===========================================================
classes = json.load(open("classes.json"))

# ===========================================================
# TRANSFORM
# ===========================================================
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],
                         [0.229,0.224,0.225])
])

# ===========================================================
# MODEL LOADER
# ===========================================================
def load_model(model_name):
    if model_name == "cnn_lstm":
        model = CNN_LSTM(num_classes=len(classes)).to(device)
        model.load_state_dict(torch.load("savedmodels/cnn_lstm_model.pth", map_location=device))

    elif model_name == "cnn_lstm_reg":
        model = CNN_LSTM_Regularized(num_classes=len(classes)).to(device)
        model.load_state_dict(torch.load("savedmodels/regularized_model.pth", map_location=device))

    else:
        raise ValueError("Invalid model selection")

    model.eval()
    return model



# ===========================================================
# FLASK APP
# ===========================================================
app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ===========================================================
# IMAGE ROUTE
# ===========================================================
@app.route("/metrics/<path:filename>")
def images(filename):
    return send_from_directory("metrics", filename)


# ===========================================================
# HTML TEMPLATE
# ===========================================================
HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Action Recognition Portal</title>
    <style>
        body {
            background: #0d0d0d;
            color: white;
            font-family: Arial;
            text-align: center;
            padding-top: 20px;
        }
        .container {
            width: 80%;
            margin: auto;
            background: #1a1a1a;
            padding: 30px;
            border-radius: 12px;
        }
        h1 { color: #00ffcc; }
        h2 { color: #33ffcc; }
        .class-box {
            background: #333;
            padding: 15px;
            border-radius: 8px;
            margin-bottom: 20px;
        }
        select {
            padding: 10px;
            background: #222;
            color: #eee;
            border: none;
            border-radius: 6px;
            margin-bottom: 15px;
        }
        img {
            width: 60%;
            margin: 15px 0;
            border-radius: 12px;
            border: 2px solid #444;
        }
        input[type=file]{
            padding: 10px;
            background: #222;
            color: #eee;
            border-radius: 6px;
        }
        input[type=submit]{
            background: #00ffcc;
            padding: 12px 25px;
            border: none;
            color: #000;
            font-weight: bold;
            border-radius: 6px;
            cursor: pointer;
            margin-top: 10px;
        }
        .prediction-box {
            margin-top: 20px;
            padding: 15px;
            font-size: 24px;
            color: #00e6ac;
        }
    </style>
</head>

<body>
<div class="container">
    <h1>🎥 Action Recognition Web App</h1>

    <h2>Available Classes:</h2>
    <div class="class-box">
        {% for cls in classes %}
            <strong>{{ cls }}</strong> &nbsp; | &nbsp;
        {% endfor %}
    </div>

    <h2>Choose Model & Upload Video:</h2>
    <form action="/" method="POST" enctype="multipart/form-data">

        <label>Select Model:</label><br>
        <select name="model">
            <option value="cnn_lstm">CNN + LSTM Model</option>
            <option value="cnn_lstm_reg">Regularized CNN + LSTM</option>
        </select>
        <br><br>

        <input type="file" name="video" accept="video/*" required>
        <br><br>

        <input type="submit" value="Predict Action">
    </form>

    {% if prediction %}
    <div class="prediction-box">Predicted Action: {{ prediction }}</div>
    {% endif %}
</div>
</body>
</html>
"""


# ===========================================================
# PREDICTION FUNCTION
# ===========================================================
def predict_action(video_path, model_name):

    model = load_model(model_name)

    frames = extract_frames(video_path, count=16)
    frames = [transform(f) for f in frames]
    seq = torch.stack(frames).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = F.softmax(model(seq), 1)[0].cpu().numpy()

    return classes[int(np.argmax(probs))]


# ===========================================================
# MAIN ROUTE
# ===========================================================
@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None

    if request.method == "POST":
        model_name = request.form.get("model")

        file = request.files["video"]
        if file:
            filename = secure_filename(file.filename)
            path = os.path.join(UPLOAD_FOLDER, filename)
            file.save(path)

            prediction = predict_action(path, model_name)

    return render_template_string(HTML, prediction=prediction, classes=classes)


# ===========================================================
# RUN APP
# ===========================================================
if __name__ == "__main__":
    print("🔥 Web App Running at → http://127.0.0.1:5000")
    app.run(debug=True)
