from ultralytics import YOLO
import cv2

model = YOLO("C:/Users/PC/runs/detect/train-4/weights/best.onnx")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)
    annotated = results[0].plot()

    cv2.imshow("YOLO Step Test", annotated)

    # small delay = continuous video
    key = cv2.waitKey(1)

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()