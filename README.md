# PDF Eye Tracking Application

A Python-based application that combines a PDF reader with webcam-based eye tracking. It allows users to read PDF documents while tracking their gaze, visualizing attention through a heatmap pointer, and interacting with the document using "dwell" gestures (staring at text) to trigger AI-powered summarization.

## 📋 Features

- **Eye Tracking**: Real-time eye tracking using MediaPipe Face Mesh with improved pupil tracking.
- **PDF Viewer**: Built-in PDF renderer with zoom and navigation controls.
- **Gaze Smoothing**: Implements `OneEuroFilter` to reduce jitter and smooth out gaze movements for a better user experience.
- **Calibration**: 5-point calibration system to map eye movements to the screen coordinates accurately.
- **Dwell Detection**: precise "dwell" mechanism detecting when you stare at a specific location to trigger actions.
- **AI Summarization**: Integrates with Google's Gemini API to summarize text you are focusing on.
- **Data Export**: Export gaze data (coordinates, timestamps, page numbers) to CSV for analysis.
- **Visualization**:
  - Gaze trail and precision area indicator.
  - Real-time smoothing graph (Raw vs Filtered input).

## 🛠 Prerequisites

Ensure you have Python 3.7+ installed.

The application relies on several libraries listed in the script:
- `opencv-python` (Computer Vision)
- `numpy` (Math operations)
- `PyMuPDF` (aka `fitz` for PDF rendering)
- `pillow` (Image handling)
- `mediappipe` (Face/Eye tracking)
- `requests` (API calls)
- `OneEuroFilter` (Signal smoothing)
- `matplotlib` (Graphing)

## 📦 Installation

1.  **Clone the repository** (or download the files):
    ```bash
    git clone <repository-url>
    cd <repository-directory>
    ```

2.  **Set up a Virtual Environment** (Recommended):
    ```bash
    python -m venv venv
    # Windows
    venv\Scripts\activate
    # Mac/Linux
    source venv/bin/activate
    ```

3.  **Install Dependencies**:
    You can install all required packages using pip:
    ```bash
    pip install opencv-python numpy PyMuPDF pillow mediapipe requests OneEuroFilter matplotlib
    ```
    *Note: The script uses `tkinter`, which is usually included with Python. If you are on Linux and get an error, you may need to install `python3-tk`.*

## ⚙️ Configuration

### API Key for Summarization
The application uses the Gemini API for summarizing text.
1.  Open `pdf-eye-tracker.py`.
2.  Locate the line:
    ```python
    self.API_KEY = "Enter your API key here"
    ```
3.  Replace the placeholder key with your valid Google GenAI (Gemini) API Key.
    *   *Warning: The default key in the script may be invalid or rate-limited. It is highly recommended to use your own.*

## 🚀 Usage

1.  **Run the Application**:
    ```bash
    python pdf-eye-tracker.py
    ```

2.  **Load a PDF**:
    - Click **"📄 Load PDF"** and select a file from your computer.

3.  **Start Tracking**:
    - Click **"👁 Start Tracking"**. The application will attempt to open your webcam (preferring external webcams first).
    - *Tip: Ensure your face is well-lit and centered in the camera frame.*

4.  **Calibrate (Crucial Step)**:
    - Click **"🎯 Calibrate"**.
    - Follow the on-screen instructions: look at the red dots (Center, corners) as they appear.
    - **Keep your head still** and move only your eyes.
    - Once finished, you will see a success message with calibration stats.

5.  **Reading & Interaction**:
    - **Pointer**: A green circle indicates where the app thinks you are looking.
    - **Dwell to Summarize**: Staring at a text block for ~2 seconds (without moving your eyes too much) will define a "dwell".
    - The text under your gaze will be extracted and, if the API key is set, summarized in the side panel.

6.  **Export Data**:
    - Click **"💾 Export"** to save your session's gaze data to a CSV file.

## 📂 File Description

- **`pdf-eye-tracker.py`**: The specific entry point and codebase. Contains:
    - `EyeTracker` class: Handles MediaPipe initialization and iris extraction.
    - `PDFEyeTrackingApp` class: Manages the GUI (Tkinter), PDF rendering, and logic integration.
- **`OneEuroFilter`**: (External Dependency) Used for filtering noisy gaze signals.

## 🔧 Troubleshooting

- **Webcam not opening**: The script tries index `1` (often external cams) then `0` (internal). If it fails, check your camera permissions or change the index in `start_tracking` method around line 724.
- **Inaccurate Tracking**:
    - Retake the calibration.
    - Ensure you are not too close or too far from the screen.
    - Avoid backlighting (excessive light behind you).
- **Import Errors**: Ensure you installed all requirements. If `OneEuroFilter` fails, ensure the package is installed (`pip install OneEuroFilter`).

