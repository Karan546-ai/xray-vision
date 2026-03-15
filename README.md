# 🔬 X-Ray Vision & Magic Hands!
**Python + OpenCV + MediaPipe**

An interactive, real-time webcam experience built with Python. Show your hands to the camera to trigger different magical effects depending on your gestures and handedness!

## ✨ Features

- **🔥 Left Hand Fire**: Pinch your left index finger and thumb together to spawn a burst of animated, flickering fire particles!
- **❤️ Right Hand Hearts**: Pinch your right index finger and thumb together to spawn floating, glowing red hearts that sway back and forth mathematically!
- **🦴 X-Ray Vision**: Point BOTH your left and right index fingers at the screen to reveal a glowing, cyan "X-ray" wireframe mesh over your face and hands within the area between your fingers. (If the X-ray is active, the particle effects are disabled so you can see clearly).

## 🛠️ Requirements & Setup

This project uses modern Python tools and models. 

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Karan546-ai/xray-vision.git
   cd xray-vision
   ```

2. **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
    *(Requires `opencv-python`, `mediapipe`, and `numpy`)*

3. **Run the App!**
    ```bash
    python xray_vision.py
    ```

## 🎮 Controls

| Gesture / Key | Action |
|---------------|--------|
| **Left hand pinch** 🤌 | 🔥 Spawns fire particles |
| **Right hand pinch** 🤌 | ❤️ Spawns floating hearts |
| **Both index fingers** ☝️☝️ | 🦴 Reveals X-ray area |
| `Q` / `Esc` | Quit Application |
| `F` | Toggle Fullscreen |

## 🧠 How It Works

- **MediaPipe Tasks API**: Uses the latest `FaceLandmarker` and `HandLandmarker` models to track 478 face landmarks and 21 hand landmarks in real-time.
- **Handedness Detection**: Dynamically separates logic based on whether the `Left` or `Right` hand is detected in frame.
- **Particle Systems**: Custom-written Physics and Rendering classes (`FireParticle`, `HeartParticle`) that update velocities, sizes, life-cycles, and colors per frame.
- **OpenCV Alpha Blending**: Utilizes extensive `cv2.addWeighted`, Gaussian Blurs, and thresholding masks to render glowing composite effects seamlessly onto the live camera feed.

---
*Created by [Karan546-ai](https://github.com/Karan546-ai)*
