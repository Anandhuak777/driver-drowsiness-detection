import csv
from datetime import datetime
import math
from pathlib import Path
import threading
import time
import winsound

import cv2
import mediapipe as mp
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
CSV_FILE = BASE_DIR / "drowsiness_log.csv"

LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
MOUTH = [61, 291, 13, 14]

st.set_page_config(page_title="Driver Drowsiness Monitor", layout="wide")

st.markdown(
    """
    <style>
    .stApp { background-color: #0F172A; color: #F8FAFC; }
    [data-testid="stMetric"] {
        background-color: #1E293B;
        padding: 14px 18px;
        border-radius: 12px;
        border: 1px solid #334155;
    }
    [data-testid="stMetricLabel"] p, [data-testid="stMetricValue"] { color: #F8FAFC !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def ear(pts):
    return (dist(pts[1], pts[5]) + dist(pts[2], pts[4])) / (2.0 * dist(pts[0], pts[3]))


def mar(pts):
    return dist(pts[2], pts[3]) / dist(pts[0], pts[1])


def get_points(landmarks, ids, w, h):
    return [(landmarks[i].x * w, landmarks[i].y * h) for i in ids]


def log_event(status, ear_val, mar_val):
    write_header = not CSV_FILE.exists()
    now = datetime.now()
    with open(CSV_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["Date", "Time", "Status", "EAR", "MAR"])
        writer.writerow([now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S"), status, f"{ear_val:.2f}", f"{mar_val:.2f}"])


def play_beep():
    winsound.Beep(1000, 300)


st.title("Driver Drowsiness & Yawning Monitor")

with st.sidebar:
    st.header("Settings")
    ear_limit = st.slider("EAR Threshold", 0.15, 0.30, 0.21, 0.01)
    drowsy_frames_needed = st.slider("Drowsy Frames", 5, 40, 20, 1)
    mar_limit = st.slider("MAR Threshold", 0.45, 0.90, 0.65, 0.05)
    sound_on = st.toggle("Alarm Sound", value=True)

left_col, right_col = st.columns([2, 1], gap="large")

with left_col:
    run_cam = st.toggle("Start Camera", value=False)
    m1, m2, m3 = st.columns(3)
    status_card = m1.empty()
    ear_card = m2.empty()
    mar_card = m3.empty()
    video_box = st.empty()

with right_col:
    st.subheader("Detection Log")
    log_box = st.empty()
    if CSV_FILE.exists():
        log_box.dataframe(pd.read_csv(CSV_FILE).tail(12), width="stretch", hide_index=True)
    else:
        log_box.info("No events logged yet.")

status_card.metric("Status", "IDLE")
ear_card.metric("Eye Ratio (EAR)", "0.00")
mar_card.metric("Mouth Ratio (MAR)", "0.00")

if run_cam:
    cap = cv2.VideoCapture(0)
    mesh = mp.solutions.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)
    drowsy_count = 0
    last_log = 0.0
    last_beep = 0.0

    try:
        while run_cam:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.05)
                continue

            h, w, _ = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = mesh.process(rgb)

            status, e_val, m_val = "ALERT", 0.0, 0.0

            if res.multi_face_landmarks:
                lm = res.multi_face_landmarks[0].landmark
                e_val = (ear(get_points(lm, LEFT_EYE, w, h)) + ear(get_points(lm, RIGHT_EYE, w, h))) / 2.0
                m_val = mar(get_points(lm, MOUTH, w, h))

                drowsy_count = drowsy_count + 1 if e_val < ear_limit else 0
                if drowsy_count >= drowsy_frames_needed:
                    status = "DROWSY"
                    if sound_on and time.time() - last_beep >= 1.0:
                        threading.Thread(target=play_beep, daemon=True).start()
                        last_beep = time.time()
                elif m_val > mar_limit:
                    status = "YAWNING"

                if status in ("DROWSY", "YAWNING") and time.time() - last_log >= 5.0:
                    log_event(status, e_val, m_val)
                    last_log = time.time()
                    log_box.dataframe(pd.read_csv(CSV_FILE).tail(12), width="stretch", hide_index=True)

            box_color = (34, 197, 94) if status == "ALERT" else (239, 68, 68)
            cv2.rectangle(rgb, (12, 12), (w - 12, h - 12), box_color, 3)

            status_card.metric("Status", status)
            ear_card.metric("Eye Ratio (EAR)", f"{e_val:.2f}")
            mar_card.metric("Mouth Ratio (MAR)", f"{m_val:.2f}")
            video_box.image(rgb, channels="RGB", width="stretch")
    finally:
        cap.release()
        mesh.close()
else:
    video_box.info("Turn on **Start Camera** to begin monitoring.")