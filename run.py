from ultralytics import YOLO
import easyocr
import cv2
from picamera2 import Picamera2
import time
import re

# Load YOLO model
model = YOLO("best.pt")

# OCR reader (CPU mode)
reader = easyocr.Reader(['en'], gpu=False)

# Initialize Pi Camera
picam2 = Picamera2()
picam2.configure(picam2.create_preview_configuration(main={"size": (640, 480)}))
picam2.start()

time.sleep(2)  # Allow camera to warm up

last_text = ""

while True:
    # Capture frame from Pi camera
    frame = picam2.capture_array()

    # Run YOLO detection
    results = model(frame, imgsz=416, conf=0.4)

    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Crop plate
        plate = frame[y1:y2, x1:x2]

        # Skip small/noisy crops
        if plate.shape[0] < 20 or plate.shape[1] < 50:
            continue

        # Preprocess for better OCR
        gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)

        # OCR
        ocr_results = reader.readtext(thresh)

        for (_, text, conf) in ocr_results:
            if conf > 0.4:
                # Clean text (only alphanumeric)
                clean_text = re.sub(r'[^A-Z0-9]', '', text)

                if clean_text != "" and clean_text != last_text:
                    print(f"Plate: {clean_text} ({conf:.2f})")
                    last_text = clean_text

                # Show text on screen
                cv2.putText(frame, clean_text, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (0, 255, 0), 2)

    # Display output
    cv2.imshow("Number Plate Detection (Pi Camera)", frame)

    # Exit on pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()
picam2.stop()