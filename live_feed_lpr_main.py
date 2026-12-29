import re, cv2, time, os, threading, queue
from datetime import datetime, timezone
from ultralytics import YOLO
import easyocr
import numpy as np
from supabase import create_client

# ── Config ────────────────────────────────────────────────────────────────────
CAMERA_IP      = "..."
RTSP_URL       = f"rtsp://{CAMERA_IP}:554/rtsp/streaming?channel=01&subtype=1"
SUPABASE_URL   = "..."
SUPABASE_KEY   = "..."
BUCKET_NAME    = "plates"
CONF_THRESHOLD = 0.5
OCR_THRESHOLD  = 0.4
FRAME_SKIP     = 3
MAX_FRAMES     = None
MODEL_PATH     = r"C:\...\best.pt"

VALID_STATE_CODES = {
    'AN','AP','AR','AS','BR','CG','CH','DD','DL','DN','GA','GJ','HP',
    'HR','JH','JK','KA','KL','LA','LD','MH','ML','MN','MP','MZ','NL',
    'OD','PB','PY','RJ','SK','TN','TR','TS','UK','UP','WB'
}

# ── Load models ───────────────────────────────────────────────────────────────
print("Loading YOLO...")
model = YOLO(MODEL_PATH)
model(np.zeros((480, 640, 3), dtype=np.uint8), verbose=False)  # warm up
print("Loading EasyOCR...")
reader = easyocr.Reader(['en'], gpu=True)
print("Connecting to Supabase...")
db = create_client(SUPABASE_URL, SUPABASE_KEY)
print("✅ All ready\n")

# ── Helpers ───────────────────────────────────────────────────────────────────
def format_plate(text):
    return re.sub(r'[^A-Z0-9]', '', text.upper())

def is_valid_plate(text):
    # Only validate first 2 chars as state code
    return len(text) >= 6 and text[:2] in VALID_STATE_CODES

def draw_overlay(frame, x1, y1, x2, y2, text, yolo_conf, ocr_conf):
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    label = f"{text}  ({ocr_conf:.2f})"
    (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(frame, (x1, y1 - h - 10), (x1 + w, y1), (0, 255, 0), -1)
    cv2.putText(frame, label, (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    return frame

# ── Log ───────────────────────────────────────────────────────────────────────
LOG_PATH = "detections.log"
if not os.path.exists(LOG_PATH):
    with open(LOG_PATH, 'w') as f:
        f.write("timestamp | plate | yolo_conf | ocr_conf\n")
        f.write("-" * 60 + "\n")

def log_detection(text, yolo_conf, ocr_conf):
    timestamp = datetime.now().isoformat()
    line = f"{timestamp} | {text} | YOLO:{yolo_conf:.2f} | OCR:{ocr_conf:.2f}"
    print(f"🚗 {line}")
    try:
        with open(LOG_PATH, 'a') as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())
    except Exception as e:
        print(f"❌ Log error: {e}")

# ── Background pipeline ───────────────────────────────────────────────────────
# YOLO detects → crop captured immediately → ocr_queue
# ocr_worker   → OCR on crop → save_queue
# save_worker  → upload image + insert DB row

ocr_queue  = queue.Queue(maxsize=20)
save_queue = queue.Queue()

saved_plates = {}  # plate_text → last saved time
saved_lock   = threading.Lock()

def ocr_worker():
    while True:
        item = ocr_queue.get()
        if item is None:
            break
        try:
            plate_crop, yolo_conf, captured_at = item
            ocr_results = reader.readtext(plate_crop)

            for (_, text, ocr_conf) in ocr_results:
                text = format_plate(text)
                if len(text) < 3 or ocr_conf < OCR_THRESHOLD:
                    continue
                if not is_valid_plate(text):
                    continue

                now = time.time()
                with saved_lock:
                    last = saved_plates.get(text)
                    if last is None or (now - last) > 15:
                        saved_plates[text] = now
                        save_queue.put((plate_crop.copy(), text, ocr_conf, yolo_conf, captured_at))
                        log_detection(text, yolo_conf, ocr_conf)

        except Exception as e:
            print(f"❌ OCR error: {e}")
        finally:
            ocr_queue.task_done()

def save_worker():
    while True:
        item = save_queue.get()
        if item is None:
            break
        try:
            plate_crop, plate_text, ocr_conf, yolo_conf, captured_at = item
            timestamp_str = captured_at.strftime("%Y%m%dT%H%M%S")
            filename      = f"{timestamp_str}_{plate_text}.jpg"

            # Upload image to Supabase Storage
            _, buffer = cv2.imencode('.jpg', plate_crop)
            img_bytes = bytes(buffer)
            db.storage.from_(BUCKET_NAME).upload(
                path=filename,
                file=img_bytes,
                file_options={"content-type": "image/jpeg"}
            )
            image_url = db.storage.from_(BUCKET_NAME).get_public_url(filename)

            # Insert row into detections table
            db.table("detections").insert({
                "timestamp":   timestamp_str,
                "plate_text":  plate_text,
                "ocr_conf":    round(float(ocr_conf), 4),
                "yolo_conf":   round(float(yolo_conf), 4),
                "image_url":   image_url,
                "state_valid": plate_text[:2] in VALID_STATE_CODES,
            }).execute()

            print(f"✅ DB saved → {plate_text} | {image_url}")

        except Exception as e:
            print(f"❌ Save error: {e}")
        finally:
            save_queue.task_done()

# Start 2 OCR threads + 1 save thread
threading.Thread(target=ocr_worker, daemon=True).start()
threading.Thread(target=ocr_worker, daemon=True).start()
threading.Thread(target=save_worker, daemon=True).start()

# ── Connect to stream ─────────────────────────────────────────────────────────
print(f"Connecting to {RTSP_URL} ...")
cap = cv2.VideoCapture(RTSP_URL)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    raise RuntimeError("❌ Could not connect to stream. Check IP, credentials, and RTSP path.")

print("✅ Stream connected! Press Q to quit.\n")

frame_count = 0

try:
    while True:
        ret, frame = cap.read()

        # Handle lost stream
        if not ret:
            print("⚠️ Stream lost. Reconnecting in 3s...")
            cap.release()
            time.sleep(3)
            cap = cv2.VideoCapture(RTSP_URL)
            continue

        frame_count += 1

        if MAX_FRAMES and frame_count > MAX_FRAMES:
            print(f"Reached MAX_FRAMES ({MAX_FRAMES}). Stopping.")
            break

        if frame_count % FRAME_SKIP != 0:
            continue

        # ── YOLO inference ────────────────────────────────────────────
        try:
            results = model(frame, conf=CONF_THRESHOLD, verbose=False)
        except Exception as e:
            print(f"⚠️ YOLO error (skipping frame {frame_count}): {e}")
            continue

        annotated   = results[0].plot()
        captured_at = datetime.now(timezone.utc)

        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            yolo_conf  = float(box.conf[0])
            plate_crop = frame[y1:y2, x1:x2]

            if plate_crop.size == 0:
                continue

            # ── Image captured immediately at detection time ───────────
            # Send to background OCR queue (non-blocking)
            if not ocr_queue.full():
                ocr_queue.put((plate_crop.copy(), yolo_conf, captured_at))

        # ── HUD ───────────────────────────────────────────────────────
        with saved_lock:
            n_saved = len(saved_plates)
        cv2.putText(annotated, f"Plates saved: {n_saved}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(annotated, f"Frame: {frame_count}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        cv2.imshow("LPR — Honeywell Impact", annotated)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\n⛔ Stopped by user.")
            break

finally:
    ocr_queue.put(None)
    ocr_queue.put(None)
    save_queue.put(None)
    cap.release()
    cv2.destroyAllWindows()
    print(f"\n✅ Done. Processed {frame_count} frames.")
    print(f"📄 Log: {LOG_PATH}")
    with saved_lock:
        print(f"\n🚗 Unique plates saved ({len(saved_plates)}):")
        for plate in sorted(saved_plates.keys()):
            print(f"   {plate}")