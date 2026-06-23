import pathlib

# Fix Linux-trained YOLOv5 models on Windows
pathlib.PosixPath = pathlib.WindowsPath

import cv2
import torch
from PIL import Image
from tkinter import Tk, filedialog
from torchvision import transforms

# ==================================
# Load Model
# ==================================
print("Loading model...")

model = torch.hub.load(
    "ultralytics/yolov5",
    "custom",
    path="best.pt"
)

model.eval()

print("\nModel loaded successfully!")

# Print class names if available
if hasattr(model, "names"):
    print("Classes:", model.names)

# ==================================
# Image Transform
# ==================================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Fallback class names
DEFAULT_CLASSES = {
    0: "10,000_xaf",
    1: "1000_xaf",
    2: "2000_xaf",
    3: "5000_xaf",
    4: "500_xaf"
}


# ==================================
# Prediction Function
# ==================================
def predict_pil_image(pil_img):
    img_tensor = transform(pil_img).unsqueeze(0)

    with torch.no_grad():
        outputs = model(img_tensor)

    probs = torch.softmax(outputs, dim=1)

    confidence, pred_idx = torch.max(probs, dim=1)

    pred_idx = pred_idx.item()
    confidence = confidence.item()

    if hasattr(model, "names"):
        label = model.names[pred_idx]
    else:
        label = DEFAULT_CLASSES[pred_idx]

    print("\nClass Probabilities")
    print("-" * 40)

    names = model.names if hasattr(model, "names") else DEFAULT_CLASSES

    for i, p in enumerate(probs[0]):
        class_name = names[i]
        print(f"{class_name:<15} : {p.item()*100:.2f}%")

    print("-" * 40)

    return label, confidence


# ==================================
# Predict From Image
# ==================================
def predict_image(image_path):
    pil_img = Image.open(image_path).convert("RGB")

    label, confidence = predict_pil_image(pil_img)

    print("\n========== RESULT ==========")
    print(f"Predicted Banknote : {label}")
    print(f"Confidence         : {confidence:.2%}")
    print("============================")


# ==================================
# Webcam Detection
# ==================================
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

        label, confidence = predict_pil_image(pil_img)

        cv2.putText(
            frame,
            f"{label}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Confidence: {confidence:.1%}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.imshow(
            "Cameroon Banknote Detector",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


# ==================================
# Main Menu
# ==================================
while True:
    print("\n===== Cameroon Banknote Detector =====")
    print("1. Predict from Image")
    print("2. Use Webcam")
    print("3. Exit")

    choice = input("Select an option: ")

    if choice == "1":
        root = Tk()
        root.withdraw()

        file_path = filedialog.askopenfilename(
            title="Select a banknote image",
            filetypes=[
                ("Images", "*.jpg *.jpeg *.png *.bmp *.webp")
            ]
        )

        if file_path:
            predict_image(file_path)

    elif choice == "2":
        webcam_detection()

    elif choice == "3":
        print("Goodbye!")
        break

    else:
        print("Invalid option. Try again.")