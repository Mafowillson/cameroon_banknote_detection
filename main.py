import pathlib

temp = pathlib.PosixPath
pathlib.PosixPath = pathlib.WindowsPath

import cv2
import torch
from PIL import Image
from tkinter import Tk, filedialog

# -------------------------------
# Load trained classification model
# -------------------------------
print("Loading model...")
model = torch.hub.load(
    'ultralytics/yolov5',
    'custom',
    path='best.pt'
)
model.eval()

# -------------------------------
# Image Prediction
# -------------------------------
def predict_image(image_path):
    img = Image.open(image_path).convert("RGB")

    results = model(img)

    print("\nPrediction Results:")
    print(results)

    try:
        pred_class = results.names[results.pred[0].argmax().item()]
        print(f"\nPredicted Banknote: {pred_class}")
    except:
        pass

# -------------------------------
# Webcam Prediction
# -------------------------------
def webcam_detection():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Could not open webcam.")
        return

    print("\nPress Q to quit.")

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        results = model(pil_img)

        label = "Unknown"

        try:
            pred_class = results.names[
                results.pred[0].argmax().item()
            ]
            label = pred_class
        except:
            pass

        cv2.putText(
            frame,
            f"Banknote: {label}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.imshow("Cameroon Banknote Detector", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# -------------------------------
# Main Menu
# -------------------------------
while True:
    print("\n===== Cameroon Banknote Detector =====")
    print("1. Predict from image")
    print("2. Use webcam")
    print("3. Exit")

    choice = input("Select an option: ")

    if choice == "1":
        root = Tk()
        root.withdraw()

        file_path = filedialog.askopenfilename(
            title="Select a banknote image",
            filetypes=[
                ("Images", "*.jpg *.jpeg *.png *.bmp")
            ]
        )

        if file_path:
            predict_image(file_path)

    elif choice == "2":
        webcam_detection()

    elif choice == "3":
        break

    else:
        print("Invalid option.")