#!/usr/bin/env python3
from flask import Flask, render_template, Response
import cv2
import numpy as np
import tensorflow as tf
from collections import deque
import socket, random, os

app = Flask(__name__)

MODEL_PATH = "model/my_model.h5"
if not os.path.exists(MODEL_PATH):
    raise SystemExit("❌ Model not found. Train first and place model/my_model.h5")

model = tf.keras.models.load_model(MODEL_PATH)
print("✅ Model loaded successfully")

IMG_SIZE = 145
SEQ_LEN = 10

frame_buffer = deque(maxlen=SEQ_LEN)
smooth_buffer = deque(maxlen=8)  # smoothing buffer (short-term)
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    camera.open(0)

def preprocess(frame):
    frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame = frame.astype(np.float32) / 255.0
    return frame

def generate_frames():
    last_label, last_conf = "Warming up...", 0.0

    # sustained drowsiness counter
    drowsy_count = 0
    CLOSED_FRAMES_THRESHOLD = 45  # ~3-4 seconds

    while True:
        success, frame = camera.read()
        if not success:
            break

        processed = preprocess(frame)
        frame_buffer.append(processed)

        if len(frame_buffer) == SEQ_LEN:
            inp = np.expand_dims(np.array(frame_buffer), axis=0)
            pred = float(model.predict(inp, verbose=0)[0][0])

            smooth_buffer.append(pred)
            avg = np.mean(smooth_buffer)

            # sustained drowsiness logic
            if avg > 0.5:
                drowsy_count += 1
            else:
                drowsy_count -= 1

            drowsy_count = max(0, min(drowsy_count, CLOSED_FRAMES_THRESHOLD))  # clamp value

            if drowsy_count >= CLOSED_FRAMES_THRESHOLD:
                label = "Drowsy"
                confidence = avg
            else:
                label = "Alert"
                confidence = 1 - avg

            last_label, last_conf = label, confidence

        # UI overlay
        color = (0, 255, 0) if last_label == "Alert" else (0, 0, 255)
        cv2.putText(frame, f"{last_label} ({last_conf:.2f})", (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, color, 3)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


@app.route("/")
def index():
    return render_template("index.html")

@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

if __name__ == "__main__":
    port = 5000
    while True:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if s.connect_ex(('127.0.0.1', port)) == 0:
            port += random.randint(1, 50)
        else:
            break
        s.close()

    print(f"✅ Running on http://127.0.0.1:{port}")
    app.run(host='0.0.0.0', port=port, debug=True)
