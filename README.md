# Driver Drowsiness & Yawning Detection Monitor

A real-time computer vision driver safety application built with Streamlit, OpenCV, and MediaPipe Face Mesh. The system tracks facial landmarks to calculate Eye Aspect Ratio (EAR) and Mouth Aspect Ratio (MAR), triggering consecutive-frame fatigue alerts, audio alarms, and CSV event logging.

## Key Features
- **Real-Time Landmark Tracking:** Uses MediaPipe Face Mesh to extract eye and mouth coordinates from live webcam video.
- **EAR & MAR Fatigue Detection:** Monitors eye closure (EAR) and yawning (MAR) across consecutive frame thresholds to prevent false alarms.
- **Audio Alarms & Event Logging:** Triggers an audio beep (`winsound`) and logs drowsiness/yawning timestamps to `drowsiness_log.csv`.
- **Interactive Streamlit Dashboard:** Displays live webcam feed, real-time metrics, and alert status in a clean dark UI.

## Tech Stack
- **Language:** Python 3.11
- **Computer Vision:** OpenCV, MediaPipe Face Mesh, NumPy
- **Web Interface:** Streamlit

## How to Run Locally
1. Clone the repository:
   ```bash
   git clone [https://github.com/Anandhuak777/driver-drowsiness-detection.git](https://github.com/Anandhuak777/driver-drowsiness-detection.git)
   cd driver-drowsiness-detection