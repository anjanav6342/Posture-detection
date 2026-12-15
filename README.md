# 🧍 Real-Time Sitting Posture Detection

A real-time sitting posture classifier that watches your webcam, detects your body pose with **MediaPipe**, and classifies your posture with a **CNN-LSTM** deep learning model. If you stay in a bad posture for too long, it warns you.

Two interfaces are included:

- **Streamlit app** (`app.py`): a simple live dashboard that uses your webcam directly.
- **FastAPI backend** (`main.py`): a REST API that accepts webcam frames from a browser frontend and returns the posture prediction.

---

## ✨ Features

- Classifies 5 sitting postures: **Upright, Leaning Forward, Leaning Back, Leaning Left, Leaning Right**
- Uses a **temporal model (CNN-LSTM)** over 30 consecutive frames, so it sees movement, not just a single still image
- **Prediction smoothing** to stop the label flickering
- **Bad-posture timer** with toast or pop-up warnings that repeat while the posture is not corrected
- Live **probability chart** and **time spent in each posture** during the session
- Configurable confidence threshold, warning delay, camera index, mirror view and left/right swap
- Per-session state in the FastAPI backend, so multiple clients can be served

---

## 🧠 How it works

```
Webcam frame
    │
    ▼
MediaPipe Pose  ──►  33 world landmarks × (x, y, z) = 99 features
    │
    ▼
Rolling buffer of the last 30 frames  →  shape (30, 99)
    │
    ▼
StandardScaler (same scaling as training)
    │
    ▼
CNN-LSTM  ──►  probabilities for 5 posture classes
    │
    ▼
Smoothing  ──►  label + confidence  ──►  PostureMonitor  ──►  warning if bad for N seconds
```

| Label | Posture | Good? |
|-------|---------|-------|
| `TUP` | Upright | ✅ |
| `TLF` | Leaning forward | ⚠️ |
| `TLB` | Leaning back | ⚠️ |
| `TLL` | Leaning left | ⚠️ |
| `TLR` | Leaning right | ⚠️ |

**Model input:** `(batch, 30, 99)`, i.e. 30 frames × 33 MediaPipe world landmarks × (x, y, z).
**Model architecture:** `Conv1D` layers to pick up short-term patterns, an `LSTM` to model change over time, `Dropout` for regularisation, and a `Dense` softmax output layer.

---

## 📁 Project structure

```
.
├── app.py                          # Streamlit real-time app
├── main.py                         # FastAPI backend (REST API)
├── static/                         # Frontend served by FastAPI (index.html)
├── Posture_Detection_Streamlit.ipynb   # Notebook: data, training and app generation
├── posture_cnn_lstm.keras          # Trained CNN-LSTM model
├── posture_label_encoder.pkl       # Label encoder (class names)
├── posture_scaler.pkl              # Fitted StandardScaler
├── requirements.txt
└── README.md
```

> The model, scaler and encoder files must sit in the same folder as the app, or you can point to their folder with the `POSTURE_MODEL_DIR` environment variable.

---

## 🛠️ Tech stack

Python · TensorFlow / Keras · MediaPipe · OpenCV · scikit-learn · NumPy · pandas · Streamlit · FastAPI

---

## 🚀 Getting started

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
```

### 2. Create a virtual environment and install dependencies

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

The notebook was developed with these versions, which are the safest to use:

```
tensorflow==2.19.1
mediapipe==0.10.9
```

### 3. Run the Streamlit app

```bash
streamlit run app.py
```

Then turn on **▶ Start webcam** in the browser.

### 4. Or run the FastAPI backend

```bash
uvicorn main:app --reload
```

Open <http://127.0.0.1:8000> for the web page, or <http://127.0.0.1:8000/docs> for the interactive API docs.

---

## 🔌 API endpoints (FastAPI)

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Serves the frontend (`static/index.html`) |
| `GET` | `/health` | Health check |
| `GET` | `/model-info` | Model and input shape details |
| `GET` | `/classes` | List of posture classes |
| `POST` | `/predict` | Send a frame (image file) and get the posture prediction |
| `DELETE` | `/reset/{session_id}` | Reset a session's frame buffer and timers |
| `GET` | `/sessions` | List active sessions |

`POST /predict` is a multipart form with these fields:

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `file` | image | required | A single webcam frame |
| `session_id` | string | `default` | Identifies the client's rolling buffer |
| `smoothing` | int | `5` | Number of predictions averaged |
| `min_conf` | float | `0.5` | Minimum confidence to trust a prediction |
| `warn_after` | float | `5.0` | Seconds of bad posture before warning |
| `swap_lr` | bool | `false` | Swap left and right labels |

---

## ⚙️ Settings (Streamlit sidebar)

| Setting | Purpose |
|---------|---------|
| Camera index | Which webcam to use (`0` = default) |
| Pose model complexity | 0, 1 or 2. Higher is more accurate but slower |
| Smoothing | Number of predictions averaged |
| Minimum confidence | Predictions below this are shown as "not sure" |
| Warn after | Seconds of bad posture before a warning |
| Mirror preview | Selfie view (display only; the model gets the un-mirrored frame) |
| Swap Left / Right | Use if the left and right labels appear reversed |

---

## 💡 Tips for best results

- Sit 1-2 m from the camera with your **head, shoulders and torso fully visible**.
- Use good, even lighting.
- The model needs **30 frames** before its first prediction, so give it a moment after starting.
- The training data had the full body in view, so a camera angle that also shows your hips works best.

---

## 🔧 Troubleshooting

| Problem | Fix |
|---------|-----|
| *Could not open the webcam* | Close other apps using the camera, or change the camera index |
| *Model files not found* | Keep the `.keras` and `.pkl` files beside the app, or set `POSTURE_MODEL_DIR` |
| Left and right appear reversed | Enable **Swap Left / Right labels** |
| MediaPipe or TensorFlow import errors | Use the pinned versions above and a clean virtual environment |

---

## 🔮 Future improvements

- Fine-tune on more users and camera setups for better generalisation
- Add desktop notifications and an audible alert
- Export a session summary report
- Deploy the FastAPI backend with a hosted frontend

---

## 📸 Demo

<!-- Add a screenshot or GIF of the app here -->
![Demo](docs/demo.gif)

---

## 👩‍💻 Author

**Anjana V**
Data Science Intern, Luminar Technolab, Kakkanad
GitHub: [@anjanav6342](https://github.com/anjanav6342)

---

## 📄 License

This project is licensed under the MIT License. Add a `LICENSE` file to the repository.
