# Monitor and count traffic with yolov10

This project implements video processing with object detection using YOLOv10 for analyzing video content and counting objects within defined zones.

## Draw polygon
![Sample Detection](img.png)
## Video demo
![Processing Demo](img2.png)
link_deomo:https://drive.google.com/file/d/1uJu_ZlYHhHaNMHNZce7nLt6ZK6s87Znm/view?usp=sharing

## Table of Contents
- [Features](#features)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Configuration](#configuration)
- [Output](#output)

## Features
- Video processing with YOLOv10 object detection
- Zone-based counting of detected objects
- Interactive output with visual zones
- Configurable detection parameters

## Project Structure
```
PythonProject/
├── test.py                 # Main script for video processing
├── video_test.mp4          # Input video file for testing
├── yolov10n.pt             # YOLOv10 model weights
├── .venv/                  # Python virtual environment
├── output_interactive/     # Output directory
│   ├── output_with_zones_fast_count_total.mp4   # Processed video with zones
│   └── zones_config_fast_count_total.json      # Zone configuration
└── README.md               # This file
```

## Requirements
- Python 3.8+
- OpenCV
- Ultralytics YOLO library
- NumPy
- JSON

## Installation
1. Clone this repository:
   ```bash

   cd PythonProject
   ```

2. Create a virtual environment:
   ```bash
   python -m venv .venv
   ```

3. Activate the virtual environment:
   - On Windows:
     ```bash
     .venv\Scripts\activate
     ```
   - On macOS/Linux:
     ```bash
     source .venv/bin/activate
     ```

4. Install required packages:
   ```bash
   pip install ultralytics opencv-python numpy
   ```

## Usage
1. Place your video file in the main directory (e.g., `video_test.mp4`)
2. Ensure you have the YOLOv10 model weights (e.g., `yolov10n.pt`)
3. Run the main script:
   ```bash
   python test.py
   ```
4. Draw

Use left mouse to score
After drawing area, right click to finish
Use Enter key to save mode and end drawing area
if drawing wrong and need to redraw, press C key to delete
code will run


## Configuration
The project supports configurable zones for counting objects. Zone configurations are stored in JSON files in the `output_interactive` directory.

## Output
Processed videos with detection zones and object counts are saved in the `output_interactive` directory:
- Video files with visual detection zones
- JSON configuration files with zone coordinates and counts



## Contributing
Contributions are welcome! Please feel free to submit a Pull Request.