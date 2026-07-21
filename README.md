# PPE Compliance Auditor

## Overview
The REAL-TIME PERSONAL PROTECTIVE EQUIPMENT (PPE) COMPLIANCE AUDITOR is an AI-powered web application that automatically detects workers and verifies whether they are wearing required Personal Protective Equipment (PPE). Using YOLOv8 object detection, the system simultaneously identifies persons, hard hats, safety vests, and safety glasses in an image.

## Folder Explanation
- `app.py`: The main Flask web server and routing logic.
- `models/`: Stores YOLOv8 model weights (e.g., `best.pt`).
- `uploads/`: Temporary storage for user-uploaded images.
- `outputs/`: Stores the annotated images after detection.
- `database/`: Stores the SQLite database (`inspections.db`).
- `static/`: Frontend CSS styles, JavaScript, and static images.
- `templates/`: HTML templates for the frontend (Jinja2).
- `utils/`: Core backend logic (database, detector, compliance, reports).
- `reports/`: Generated PDF and CSV reports.

## Dependencies
The project relies on:
- Flask (Web framework)
- Ultralytics (YOLOv8 inference)
- OpenCV / Pillow (Image processing)
- SQLite3 (built-in, for history)
- fpdf2 (PDF report generation)

## Installation Steps
1. Clone this repository or download the folder.
2. Ensure you have Python 3.8+ installed.
3. Open a terminal in the project root directory.
4. (Optional but recommended) Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
5. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
6. Ensure your YOLOv8 weights file is placed at `models/best.pt`.
7. Start the application:
   ```bash
   python app.py
   ```
8. Open your browser and navigate to `http://127.0.0.1:5000`.

## Project Workflow
1. **Upload**: User uploads an image via the web dashboard.
2. **Inference**: Flask sends the image to `detector.py`, which loads the YOLOv8 model and performs inference.
3. **Compliance Check**: `compliance.py` analyzes the bounding boxes to match PPE items (hardhats, vests, glasses) to each detected person based on spatial geometry.
4. **Drawing**: The system annotates the image with green boxes (compliant) and red boxes (non-compliant).
5. **Storage**: The results and metadata are stored in the SQLite database via `database.py`.
6. **Result Page**: The annotated image and detailed compliance statistics are presented to the user.
7. **Reports/Analytics**: The user can download PDF/CSV reports and view aggregate analytics charts.

## Custom Models

### How to Replace Trained Weights
By default, the application looks for a model at `models/best.pt`. If you have newly trained weights, simply rename your weights file to `best.pt` and replace the existing file in the `models/` directory.

### How to Train Custom Model
To train your own YOLOv8 model for PPE detection:
1. Prepare a dataset (e.g., in YOLO format) with classes: `person`, `hard-hat`, `safety-vest`, `safety-glasses`.
2. Install `ultralytics`.
3. Run the following command in terminal:
   ```bash
   yolo train data=path/to/dataset.yaml model=yolov8n.pt epochs=100 imgsz=640
   ```
4. The trained weights will be saved in `runs/detect/train/weights/best.pt`.
5. Copy this `best.pt` file to the `models/` directory of this project.

## Future Improvements
- Real-time video stream processing.
- RTSP camera integration.
- Export to Excel (`.xlsx`).
- Role-based access control (Admin vs. User).
- Webhooks for non-compliance alerts (e.g., Slack, Email).
