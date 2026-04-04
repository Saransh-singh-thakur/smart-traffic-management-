Smart Traffic Management System (STMS) 🚦

An AI-powered, adaptive traffic signaling system designed to reduce urban congestion by dynamically adjusting green light durations based on real-time traffic density.

📌 Project Overview

Traditional traffic lights operate on fixed timers, leading to unnecessary waiting times when one lane is empty and another is congested. This project implements a Computer Vision based solution that "sees" the traffic using cameras and calculates the optimal green light time for each lane.

Key Features

Real-time Vehicle Detection: Uses OpenCV and Haar Cascades (or YOLO) to identify vehicles in video streams.

Dynamic Timing Logic: Automatically extends green light duration for high-density lanes.

Edge Computing: Designed to run on low-cost hardware like the Raspberry Pi.

Visual Simulation: Includes a graphical overlay showing vehicle counts and simulated signal states.

🛠️ Technology Stack

Language: Python 3.x

Computer Vision: OpenCV (Open Source Computer Vision Library)

Hardware: Raspberry Pi 4, Smartphone (as IP Camera), LEDs, and Relays.

Models: Haar Cascade Classifiers / YOLOv3-tiny.

🚀 Getting Started

1. Prerequisites

Ensure you have Python installed on your system. Install the required libraries using pip:

pip install opencv-python numpy


2. Hardware Setup (Small Scale)

Camera: Install the "IP Webcam" app on your smartphone to stream video to your laptop/Pi.

Traffic Lights: (Optional) Connect Red, Yellow, and Green LEDs to the Raspberry Pi GPIO pins.

Environment: Set up a mock intersection using toy cars on a high-contrast surface.

3. Installation

Clone this repository or download the source code.

Download the detection model file (cars.xml or yolov3-tiny.weights) and place it in the project root folder.

Update the URL variable in smart_traffic_system.py with your IP Webcam address.

4. Running the Project

Execute the main script:

python smart_traffic_system.py


📊 System Logic

Acquisition: The system captures live frames from the IP camera.

Processing: OpenCV defines Regions of Interest (ROI) for each lane.

Detection: The AI model counts vehicles within these ROIs.

Decision: The system applies the formula:

Green_Time = Base_Time + (Vehicle_Count * Weight)

Actuation: The system switches the virtual (or physical) lights based on calculated timers.

📈 Future Scope

YOLO Integration: Transitioning to YOLOv8 for higher detection accuracy in low-light conditions.

Emergency Vehicle Preemption: Adding sound or visual recognition for ambulances to grant immediate green lights.

IoT Connectivity: Sending traffic data to a central cloud server for city-wide traffic analytics.

👨‍💻 Author

[saransh singh thakur] Student / Developer
