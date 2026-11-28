from ultralytics import YOLO
import cv2

# =========================
# LOAD MODEL
# =========================

model = YOLO(
    r"C:\Users\DELL\Documents\Science_Project\Project\yolov8_pothole_best.pt"
)

# =========================
# LOAD IMAGE
# =========================

image_path = r"C:\Users\DELL\Documents\Science_Project\Project\road.jpg"

image = cv2.imread(image_path)

# =========================
# DETECTION
# =========================

results = model(
    image,
    conf=0.55,
    iou=0.60
)

pothole_count = 0

for box in results[0].boxes:

    x1, y1, x2, y2 = map(int, box.xyxy[0])

    width = x2 - x1
    height = y2 - y1
    area = width * height

    # Ignore tiny detections
    if area < 1500:
        continue

    pothole_count += 1

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        3
    )

    cv2.putText(
        image,
        "POTHOLE",
        (x1, y1 - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

# =========================
# RISK LEVEL
# =========================

if pothole_count <= 2:
    risk = "LOW"
    risk_color = (0, 255, 0)

elif pothole_count <= 4:
    risk = "MEDIUM"
    risk_color = (0, 255, 255)

else:
    risk = "HIGH"
    risk_color = (0, 0, 255)

# =========================
# DASHBOARD
# =========================

overlay = image.copy()

cv2.rectangle(
    overlay,
    (10, 10),
    (320, 120),
    (0, 0, 0),
    -1
)

cv2.addWeighted(
    overlay,
    0.35,
    image,
    0.65,
    0,
    image
)

cv2.putText(
    image,
    "SMART ROAD SAFETY AI",
    (20, 35),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    (255, 255, 255),
    2
)

cv2.putText(
    image,
    f"Potholes : {pothole_count}",
    (20, 70),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    (0, 255, 255),
    2
)

cv2.putText(
    image,
    f"Risk : {risk}",
    (20, 105),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    risk_color,
    2
)

# =========================
# SAVE OUTPUT
# =========================

output_path = "pothole_result.jpg"

cv2.imwrite(output_path, image)

print(f"Saved: {output_path}")

# =========================
# SHOW RESULT
# =========================

cv2.imshow("Pothole Detection", image)
cv2.waitKey(0)
cv2.destroyAllWindows()