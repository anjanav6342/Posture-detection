
"""
Real-Time Sitting Posture Detection
FastAPI + MediaPipe Pose + CNN-LSTM

Model input:
30 frames x 99 features
33 MediaPipe WORLD landmarks x (x, y, z)
"""

import os
import time
import uuid
from pathlib import Path
from collections import deque

import cv2
import joblib
import mediapipe as mp
import numpy as np
import tensorflow as tf

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles


# ---------------------------------------------------------
# PATHS AND CONFIGURATION
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

MODEL_DIR = Path(
    os.environ.get("POSTURE_MODEL_DIR", str(BASE_DIR))
)

MODEL_FILE = MODEL_DIR / "posture_cnn_lstm.keras"
ENCODER_FILE = MODEL_DIR / "posture_label_encoder.pkl"
SCALER_FILE = MODEL_DIR / "posture_scaler.pkl"

SEQUENCE_LENGTH = 30
TOTAL_FEATURES = 99


# ---------------------------------------------------------
# POSTURE LABELS
# ---------------------------------------------------------

POSTURES = {
    "TUP": (
        "Upright",
        True,
        "Great posture - keep it up."
    ),
    "TLF": (
        "Leaning Forward",
        False,
        "You are leaning forward. Sit back and relax your shoulders."
    ),
    "TLB": (
        "Leaning Backward",
        False,
        "You are leaning backward. Bring your back closer to the chair support."
    ),
    "TLL": (
        "Leaning Left",
        False,
        "You are leaning to the left. Center your body."
    ),
    "TLR": (
        "Leaning Right",
        False,
        "You are leaning to the right. Center your body."
    ),
}


# ---------------------------------------------------------
# LOAD TRAINED MODEL
# ---------------------------------------------------------

print("Loading trained posture detection model...")

for required_file in [MODEL_FILE, ENCODER_FILE, SCALER_FILE]:
    if not required_file.exists():
        raise FileNotFoundError(
            f"Required model file not found: {required_file}"
        )

model = tf.keras.models.load_model(MODEL_FILE)
encoder = joblib.load(ENCODER_FILE)
scaler = joblib.load(SCALER_FILE)

classes = [str(c) for c in encoder.classes_]

if scaler.n_features_in_ != TOTAL_FEATURES:
    raise ValueError(
        f"Scaler expects {scaler.n_features_in_} features, "
        f"but this application expects {TOTAL_FEATURES}."
    )

model_input_shape = model.input_shape

if model_input_shape[-2:] != (SEQUENCE_LENGTH, TOTAL_FEATURES):
    raise ValueError(
        f"Unexpected model input shape: {model_input_shape}. "
        f"Expected (None, {SEQUENCE_LENGTH}, {TOTAL_FEATURES})."
    )

print("Model loaded successfully!")
print("Posture classes:", classes)
print("Model input shape:", model_input_shape)
print("Scaler features:", scaler.n_features_in_)


# ---------------------------------------------------------
# MEDIAPIPE INITIALIZATION
# ---------------------------------------------------------

mp_pose = mp.solutions.pose

print("MediaPipe Pose will be initialized for each session.")


# ---------------------------------------------------------
# LANDMARK EXTRACTION
# ---------------------------------------------------------

def world_vector(world_landmarks):
    """
    Extract 33 MediaPipe WORLD landmarks.

    Each landmark contains:
    x, y, z

    Total features = 33 x 3 = 99
    """

    points = np.array(
        [
            [point.x, point.y, point.z]
            for point in world_landmarks.landmark
        ],
        dtype=np.float32
    )

    vector = points.reshape(-1)

    if vector.shape[0] != TOTAL_FEATURES:
        raise ValueError(
            f"Expected 99 features, received {vector.shape[0]}"
        )

    return vector


# ---------------------------------------------------------
# POSTURE PREDICTOR
# ---------------------------------------------------------

class PosturePredictor:

    def __init__(self, smoothing=5):

        self.buffer = deque(maxlen=SEQUENCE_LENGTH)
        self.recent = deque(maxlen=max(1, int(smoothing)))

    def reset(self):

        self.buffer.clear()
        self.recent.clear()

    def set_smoothing(self, value):

        value = max(1, int(value))

        if self.recent.maxlen != value:
            self.recent = deque(
                self.recent,
                maxlen=value
            )

    @property
    def frames(self):
        return len(self.buffer)

    def push(self, vector):

        self.buffer.append(vector)

    def predict(self):

        if len(self.buffer) < SEQUENCE_LENGTH:
            return None

        sequence = np.asarray(
            self.buffer,
            dtype=np.float32
        )

        # Apply the same scaler used during training.
        sequence = scaler.transform(sequence)

        sequence = sequence.reshape(
            1,
            SEQUENCE_LENGTH,
            TOTAL_FEATURES
        )

        # CNN-LSTM prediction
        predictions = model(
            sequence,
            training=False
        ).numpy()[0]

        # Smooth recent predictions
        self.recent.append(predictions)

        average_predictions = np.mean(
            self.recent,
            axis=0
        )

        best_index = int(
            np.argmax(average_predictions)
        )

        label = classes[best_index]

        confidence = float(
            average_predictions[best_index]
        )

        probabilities = {
            class_name: float(probability)
            for class_name, probability
            in zip(classes, average_predictions)
        }

        return label, confidence, probabilities


# ---------------------------------------------------------
# POSTURE MONITOR
# ---------------------------------------------------------

class PostureMonitor:

    def __init__(self, warn_after=5.0, repeat_every=10.0):

        self.warn_after = float(warn_after)
        self.repeat_every = float(repeat_every)

        self.reset()

    def reset(self):

        self.bad_label = None
        self.bad_since = None
        self.last_alert = None
        self.last_time = None

        self.seconds = {
            label: 0.0
            for label in POSTURES
        }

    def break_streak(self):

        self.bad_label = None
        self.bad_since = None
        self.last_time = None

    def update(
        self,
        label,
        confidence,
        min_conf=0.5,
        warn_after=None
    ):

        if warn_after is not None:
            self.warn_after = float(warn_after)

        now = time.time()

        delta = (
            0.0
            if self.last_time is None
            else min(now - self.last_time, 1.0)
        )

        self.last_time = now

        if label is None or confidence < min_conf:
            return None

        if label not in POSTURES:
            return None

        self.seconds[label] += delta

        name, is_good, advice = POSTURES[label]

        # Good posture clears the warning timer.
        if is_good:

            self.bad_label = None
            self.bad_since = None
            self.last_alert = None

            return None

        # A new incorrect posture starts a new timer.
        if label != self.bad_label:

            self.bad_label = label
            self.bad_since = now
            self.last_alert = None

        bad_duration = now - self.bad_since

        if bad_duration < self.warn_after:
            return None

        new_alert = (
            self.last_alert is None
            or now - self.last_alert >= self.repeat_every
        )

        if new_alert:
            self.last_alert = now

        message = (
            f"WARNING: Bad posture ({name}) for "
            f"{int(bad_duration)} seconds. {advice}"
        )

        return {
            "label": label,
            "seconds": round(bad_duration, 1),
            "message": message,
            "new_alert": new_alert
        }


# ---------------------------------------------------------
# SESSION MANAGEMENT
# ---------------------------------------------------------

sessions = {}


def create_session():

    session_id = str(uuid.uuid4())

    pose_detector = mp_pose.Pose(
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    sessions[session_id] = {
        "predictor": PosturePredictor(smoothing=5),
        "monitor": PostureMonitor(),
        "pose": pose_detector,
        "misses": 0
    }

    return session_id


def get_session(session_id):

    if session_id not in sessions:
        sessions[session_id] = {
            "predictor": PosturePredictor(smoothing=5),
            "monitor": PostureMonitor(),
            "pose": mp_pose.Pose(
                model_complexity=1,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            ),
            "misses": 0
        }

    return sessions[session_id]


def reset_session(session_id):

    session = sessions.get(session_id)

    if session is None:
        return False

    session["predictor"].reset()
    session["monitor"].reset()
    session["misses"] = 0

    return True


def remove_session(session_id):

    session = sessions.pop(session_id, None)

    if session is not None:
        session["pose"].close()
        return True

    return False


# ---------------------------------------------------------
# FASTAPI APPLICATION
# ---------------------------------------------------------

app = FastAPI(
    title="Real-Time Posture Detection API",
    description="Posture detection using MediaPipe and CNN-LSTM",
    version="1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

if STATIC_DIR.exists():

    app.mount(
        "/static",
        StaticFiles(directory=str(STATIC_DIR)),
        name="static"
    )


# ---------------------------------------------------------
# HOME PAGE
# ---------------------------------------------------------

@app.get("/")
async def home():

    index_file = STATIC_DIR / "index.html"

    if not index_file.exists():
        raise HTTPException(
            status_code=404,
            detail="static/index.html was not found."
        )

    return FileResponse(index_file)


# ---------------------------------------------------------
# HEALTH CHECK
# ---------------------------------------------------------

@app.get("/health")
async def health():

    return {
        "status": "running",
        "message": "Posture Detection API is working",
        "model_loaded": model is not None,
        "classes": classes,
        "sequence_length": SEQUENCE_LENGTH,
        "features": TOTAL_FEATURES
    }


# ---------------------------------------------------------
# MODEL INFORMATION
# ---------------------------------------------------------

@app.get("/model-info")
async def model_info():

    return {
        "model_name": "CNN-LSTM",
        "input_shape": list(model.input_shape),
        "sequence_length": SEQUENCE_LENGTH,
        "features": TOTAL_FEATURES,
        "classes": classes
    }


@app.get("/classes")
async def get_classes():

    return {
        "classes": classes,
        "postures": {
            key: value[0]
            for key, value in POSTURES.items()
        }
    }


# ---------------------------------------------------------
# PREDICTION ENDPOINT
# ---------------------------------------------------------

@app.post("/predict")
async def predict_posture(
    file: UploadFile = File(...),
    session_id: str = Form("default"),
    smoothing: int = Form(5),
    min_conf: float = Form(0.5),
    warn_after: float = Form(5.0),
    swap_lr: bool = Form(False)
):

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image."
        )

    if not 1 <= smoothing <= 15:
        raise HTTPException(
            status_code=400,
            detail="Smoothing must be between 1 and 15."
        )

    if not 0.0 <= min_conf <= 1.0:
        raise HTTPException(
            status_code=400,
            detail="Minimum confidence must be between 0 and 1."
        )

    if warn_after < 1:
        raise HTTPException(
            status_code=400,
            detail="Warning time must be at least 1 second."
        )

    try:

        image_bytes = await file.read()

        image_array = np.frombuffer(
            image_bytes,
            dtype=np.uint8
        )

        frame = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR
        )

        if frame is None:
            raise HTTPException(
                status_code=400,
                detail="Could not decode the uploaded image."
            )

        session = get_session(session_id)

        predictor = session["predictor"]
        monitor = session["monitor"]
        pose_detector = session["pose"]

        predictor.set_smoothing(smoothing)

        # Convert BGR image to RGB for MediaPipe.
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        result = pose_detector.process(rgb_frame)

        # -------------------------------------------------
        # NO PERSON DETECTED
        # -------------------------------------------------

        if (
            not result.pose_landmarks
            or not result.pose_world_landmarks
        ):

            session["misses"] += 1

            if session["misses"] > 10:
                predictor.reset()
                monitor.break_streak()

            return {
                "status": "no_person",
                "message": "No person detected. Move into camera view.",
                "frames_collected": predictor.frames,
                "label": None,
                "posture_name": "No person detected",
                "confidence": 0.0,
                "confidence_percent": 0.0,
                "posture_type": "unknown",
                "advice": "Keep your head, shoulders and body visible.",
                "warning": None,
                "alert_required": False,
                "statistics": {
                    POSTURES[key][0]: round(value, 1)
                    for key, value in monitor.seconds.items()
                },
                "probabilities": {}
            }

        session["misses"] = 0

        # -------------------------------------------------
        # EXTRACT WORLD LANDMARKS
        # -------------------------------------------------

        vector = world_vector(
            result.pose_world_landmarks
        )

        predictor.push(vector)

        # -------------------------------------------------
        # WAIT FOR 30 FRAMES
        # -------------------------------------------------

        if predictor.frames < SEQUENCE_LENGTH:

            return {
                "status": "collecting",
                "message": "Collecting frames...",
                "frames_collected": predictor.frames,
                "label": None,
                "posture_name": "Analyzing...",
                "confidence": 0.0,
                "confidence_percent": 0.0,
                "posture_type": "unknown",
                "advice": "Please remain in camera view.",
                "warning": None,
                "alert_required": False,
                "statistics": {
                    POSTURES[key][0]: round(value, 1)
                    for key, value in monitor.seconds.items()
                },
                "probabilities": {}
            }

        # -------------------------------------------------
        # MODEL PREDICTION
        # -------------------------------------------------

        prediction = predictor.predict()

        if prediction is None:
            raise HTTPException(
                status_code=500,
                detail="Model prediction could not be generated."
            )

        label, confidence, probabilities = prediction

        # Optional left/right correction.
        if swap_lr:

            swap = {
                "TLL": "TLR",
                "TLR": "TLL"
            }

            label = swap.get(label, label)

            probabilities = {
                swap.get(key, key): value
                for key, value in probabilities.items()
            }

        posture_name, is_good, advice = POSTURES[label]

        # -------------------------------------------------
        # WARNING AND STATISTICS
        # -------------------------------------------------

        warning_details = monitor.update(
            label=label,
            confidence=confidence,
            min_conf=min_conf,
            warn_after=warn_after
        )

        warning_message = (
            warning_details["message"]
            if warning_details
            else None
        )

        alert_required = (
            warning_details["new_alert"]
            if warning_details
            else False
        )

        statistics = {
            POSTURES[key][0]: round(value, 1)
            for key, value in monitor.seconds.items()
        }

        # -------------------------------------------------
        # RESPONSE
        # -------------------------------------------------

        return {
            "status": "success",
            "message": "Posture prediction successful",
            "frames_collected": predictor.frames,

            "label": label,
            "posture_name": posture_name,

            "confidence": confidence,
            "confidence_percent": round(confidence * 100, 2),

            "posture_type": (
                "good" if is_good else "bad"
            ),

            "advice": advice,

            "warning": warning_message,
            "warning_details": warning_details,
            "alert_required": alert_required,

            "statistics": statistics,

            "probabilities": probabilities
        }

    except HTTPException:
        raise

    except Exception as error:

        print("Prediction error:", str(error))

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )


# ---------------------------------------------------------
# RESET SESSION
# ---------------------------------------------------------

@app.delete("/reset/{session_id}")
async def reset_posture_session(session_id: str):

    reset_session(session_id)

    return {
        "status": "success",
        "message": "Posture session reset successfully"
    }


# ---------------------------------------------------------
# LIST ACTIVE SESSIONS
# ---------------------------------------------------------

@app.get("/sessions")
async def active_sessions():

    return {
        "total_sessions": len(sessions),
        "sessions": list(sessions.keys())
    }


# ---------------------------------------------------------
# SHUTDOWN
# ---------------------------------------------------------

@app.on_event("shutdown")
async def shutdown_event():

    for session_id in list(sessions.keys()):
        remove_session(session_id)

    print("All posture detection sessions closed.")
