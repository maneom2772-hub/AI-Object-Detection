  🚀 AI-Powered Object Detection System

An AI-powered object detection application built using **Python, Flask, YOLOv8-World, OpenCV, and JavaScript**. This application identifies and detects multiple objects in uploaded images and live camera streams using deep learning and computer vision.

The system displays detected objects with bounding boxes, class labels, and confidence scores through an interactive web interface.

  📌 About The Project

AI-Powered Object Detection System is a web-based computer vision application designed to make object detection simple and accessible.

The application uses the YOLOv8-World deep learning model to identify objects from images and live camera input. It also supports customizable object classes through text prompts, allowing users to specify which objects the model should detect.

The project demonstrates the practical integration of artificial intelligence, deep learning, computer vision, backend development, and frontend technologies.

 ✨ Features

- AI-Powered Object Detection:** Detects multiple objects using the YOLOv8-World model.
- Real-Time Camera Detection:** Performs object detection through a live camera stream.
- Image Upload & Analysis:** Upload images and automatically identify objects.
- Open-Vocabulary Detection:** Supports customizable object categories using text prompts.
- Bounding Box Visualization:** Highlights detected objects with bounding boxes and labels.
- Confidence Scores:** Displays confidence percentages for detected objects.
- Voice Feedback:** Announces detected object names using browser text-to-speech.
- Interactive Interface:** Modern and user-friendly web interface.
- Dark Mode:** Supports a dark-themed user interface.
- Drag & Drop Upload:** Easily upload images by dragging and dropping files.
- Detection Management:** View and clear detection results.

🛠️ Technologies Used

| Technology     | Purpose |
 
| Python        | Backend programming |
| Flask         | Web application framework |
| YOLOv8-World  | Deep learning object detection |
| PyTorch       | Deep learning model execution |
| OpenCV        | Image and video processing |
| HTML5         | Frontend structure |
| CSS3          | Styling and responsive UI |
| JavaScript    | Frontend interactions |
| Git & GitHub  | Version control and project hosting |

 📁 Project Structure

 
AI-Object-Detection/
│
├── app.py
├── requirement.txt
├── README.md
├── .gitignore
│
├── templates/
│   └── index.html
│
├── static/
│   ├── css/
│   │   └── style.css
│   │
│   ├── js/
│   │   └── script.js
│   │
│   └── detections/
│
└── screenshots/
    ├── home.png
    ├── detection.png
    └── camera.png
```

  🚀 Getting Started

Follow these instructions to set up and run the project on your local computer.

  🧠Prerequisites

- Python 3.10 or later
- pip (Python package manager)
- Git
- Webcam (for live camera detection)

 Installation

1. Clone the repository

```bash
git clone https://github.com/maneom2772-hub/AI-Object-Detection.git
```

2. Navigate to the project directory**

```bash
cd AI-Object-Detection
```

3. Create a virtual environment**

```bash
python -m venv venv
```

4. Activate the virtual environment**

For Windows:

```bash
venv\Scripts\activate
```

5. Install the required dependencies**

```bash
pip install -r requirement.txt
```

6. Run the application**

```bash
python app.py
```

7. Open the application in your browser**

```text
http://127.0.0.1:5000/
```

The YOLOv8-World model weights may be downloaded automatically by Ultralytics when the application first loads the model, if they are not already available locally.

 💻 Usage

1. Open the application in your web browser.
2. Upload an image using the upload section or drag-and-drop functionality.
3. Click the detection button to analyze the image.
4. View the detected objects, bounding boxes, and confidence scores.
5. Use the live camera option to perform real-time object detection.
6. Listen to voice feedback for detected object names.
7. Clear the results when finished.

 🧠 How It Works

1. The user uploads an image or starts the live camera.
2. Flask receives and processes the image or video frames.
3. The YOLOv8-World model performs object detection using the configured object classes.
4. OpenCV processes the image and visualizes the detection results.
5. The application returns the annotated image and detection information.
6. JavaScript displays the results through the web interface.
7. Browser text-to-speech provides optional voice feedback.

 📸 Application Screenshots

 1. Home Page

The main interface for uploading images and accessing object detection features.

![Home Page](screenshots/home.png)

 2. Object Detection Results

Displays detected objects with bounding boxes, labels, and confidence scores.

![Detection Results](screenshots/detection.png)

 3. Live Camera Detection

Demonstrates real-time object detection using the camera.

![Live Camera Detection](screenshots/camera.png)

 🎯 Project Objectives

- Build a practical AI-based object detection application.
- Apply deep learning and computer vision concepts.
- Integrate YOLOv8-World with a Flask web application.
- Support image-based and live camera-based detection.
- Develop an interactive and accessible user interface.

 🔮 Future Improvements

- Improve detection performance through task-specific fine-tuning.
- Implement object tracking across video frames.
- Add detection history and analytics.
- Support video file uploads.
- Optimize inference speed for real-time applications.
- Deploy the application on a cloud platform.

 ⚠️ Limitations

- Detection accuracy depends on image quality, object visibility, model confidence, and selected object classes.
- Small, blurred, or partially hidden objects may not be detected correctly.
- The system does not guarantee 100% detection accuracy.
- Live camera functionality requires camera access and a compatible environment.

 🤝 Contributing

Contributions are welcome!

1. Fork this repository.
2. Create a new feature branch.
3. Make your changes.
4. Commit your changes.
5. Push your branch to GitHub.
6. Submit a Pull Request.

  📄 License

A license has not yet been specified for this project. Please contact the author before redistributing or reusing the source code.

  👨‍💻 Developer

Om Mane

GitHub: [maneom2772-hub](https://github.com/maneom2772-hub)

Project Repository: [AI-Object-Detection](https://github.com/maneom2772-hub/AI-Object-Detection)

---

⭐ If you find this project interesting, consider giving the repository a star!
