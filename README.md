# Cameroon Banknote Detector

A simple Python application that loads a YOLOv5 custom-trained model to classify and detect Cameroon banknotes.

## Project structure

- `main.py` - Primary application with image prediction and webcam detection.
- `test.py` - Alternate prediction script that also supports webcam detection.
- `best.pt` - Pretrained YOLOv5 model weights used by the application.
- `requirements.txt` - Python dependencies for the project.

## Requirements

- Python 3.10+ recommended
- `best.pt` model file must be present in the project root
- A working webcam for live detection mode

## Installation

1. Create and activate a virtual environment (recommended):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

## Running the project

From the project root, run:

```powershell
python main.py
```

The application presents a simple menu:

1. Predict from Image - opens a file picker to choose an image file
2. Use Webcam - starts live webcam detection
3. Exit - quits the program

## Notes

- Make sure `best.pt` is available in the same folder as `main.py`.
- The application uses `torch.hub.load` to load the YOLOv5 custom model.
- Image prediction supports common image formats such as `.jpg`, `.jpeg`, `.png`, `.bmp`, and `.webp`.

## Troubleshooting

- If the webcam does not open, verify your camera is connected and not already in use.
- On Windows, OpenCV and Tkinter should work automatically with standard Python installations.
