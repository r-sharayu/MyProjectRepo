# Smart Road Safety Monitor using AI
import time
import sys
from datetime import datetime
import cv2
from ultralytics import YOLO

# Cross-platform sound handling (Frequency Beep)
try:
    import winsound
    def play_alert():
        # 1000Hz beep sound (0.3 ) - एक स्पष्ट सेफ्टी अलर्ट आवाज
        winsound.Beep(1000, 300)
except ImportError:
    def play_alert():
        print("\a", end="", flush=True)  # Fallback terminal bell for Linux/macOS

# =========================
# INITIALIZATION & SETUP
# =========================
MODEL_PATH = r"C:\Users\DELL\Documents\Science_Project\Project\yolov8_pothole_best.pt"
VIDEO_PATH = r"C:\Users\DELL\Documents\Science_Project\Project\road.mp4"

model = YOLO(MODEL_PATH)
cap = cv2.VideoCapture(VIDEO_PATH)

prev_frame_time = 0
last_alert_time = 0 
ALERT_COOLDOWN = 2.0  # Seconds

def classify_severity(area):
    if area < 3500:
        return (0, 255, 0), "Small"       # Green
    elif area < 9000:
        return (0, 255, 255), "Medium"    # Yellow
    return (0, 0, 255), "Large"           # Red

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (960, 540))

    # FPS Calculation
    new_frame_time = time.time()
    time_diff = new_frame_time - prev_frame_time
    fps = 1 / time_diff if time_diff > 0 else 0
    prev_frame_time = new_frame_time

    # Run direct object detection (Stream mode for speed)
    results = model.predict(
        frame, 
        conf=0.45, 
        iou=0.50, 
        verbose=False,
        stream=False
    )

    current_frame_potholes = 0

    # Process Detections safely
    if len(results) > 0 and results[0].boxes is not None and len(results[0].boxes) > 0:
        # Transfer boxes to CPU once as integers
        boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)

        for x1, y1, x2, y2 in boxes:
            area = (x2 - x1) * (y2 - y1)

            # Noise filter
            if area < 1000:
                continue

            current_frame_potholes += 1
            box_color, severity_label = classify_severity(area)

            # Drawing Bounding Box
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

            # Label Placement (Fixed label text overflow boundary)
            label_text = f"Damage | {severity_label}"
            (text_w, text_h), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            
            # Position box safely above boundary, or inside if near top border
            label_y1 = max(y1 - text_h - 6, 0)
            label_y2 = y1 if y1 - text_h - 6 >= 0 else y1 + text_h + 6

            cv2.rectangle(frame, (x1, label_y1), (x1 + text_w + 4, label_y2), box_color, -1)
            cv2.putText(
                frame, 
                label_text, 
                (x1 + 2, label_y2 - 2 if y1 - text_h - 6 >= 0 else label_y2 - 4), 
                cv2.FONT_HERSHEY_SIMPLEX,  
                0.45, 
                (0, 0, 0), 
                1
            )

    # Risk Assessment Logic (0 = SAFE, 1 = LOW, 2-3 = MEDIUM, >3 = HIGH)
    if current_frame_potholes == 0:
        risk, risk_color, road_status = "NONE", (255, 255, 255), "SAFE"
    elif current_frame_potholes == 1:
        risk, risk_color, road_status = "LOW", (0, 255, 0), "GOOD"
    elif current_frame_potholes <= 3:
        risk, risk_color, road_status = "MEDIUM", (0, 255, 255), "MODERATE"
    else:
        risk, risk_color, road_status = "HIGH", (0, 0, 255), "POOR"

    # AUDIO ALERT TRIGGER (Trigger on HIGH risk / >3 potholes)
    if current_frame_potholes > 3 and (new_frame_time - last_alert_time) > ALERT_COOLDOWN:
        play_alert()
        last_alert_time = new_frame_time

    # Dashboard Overlay (Partial region blend instead of full frame copy)
    overlay = frame[10:150, 10:350].copy()
    cv2.rectangle(overlay, (0, 0), (340, 140), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.35, frame[10:150, 10:350], 0.65, 0, frame[10:150, 10:350])

    # Telemetry Text
    cv2.putText(frame, "AI ROAD MONITOR", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.putText(frame, f"Active Potholes : {current_frame_potholes}", (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
    cv2.putText(frame, f"Risk Level : {risk}", (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.55, risk_color, 2)
    cv2.putText(frame, f"Road Status : {road_status}", (20, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    # Clock & FPS Display
    current_clock = datetime.now().strftime("%H:%M:%S")
    cv2.putText(frame, f"FPS: {int(fps)} | {current_clock}", (730, 525), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    if risk == "HIGH":
        cv2.rectangle(frame, (0, 0), (960, 540), (0, 0, 255), 4)

    cv2.imshow("Smart Road Safety Monitor", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


cap.release()
cv2.destroyAllWindows()





