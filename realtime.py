import cv2
import time
from ultralytics import YOLO

cap = cv2.VideoCapture(0)
cap.set(3,640)
cap.set(4,480)

model = YOLO("yolov5nu.pt")

prev_frame_time = 0

while True:
    success, img = cap.read()
    if not success:
        break

    results = model(img)


    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            if cls == 0:
                x1,y1,x2,y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cv2.rectangle(img,(x1,y1),(x2,y2),(0,255,0),2)
                label = f"Person {conf: .2f}"
                cv2.putText(img, label,(x1,y1 - 10),cv2.FONT_HERSHEY_SIMPLEX, 0.6,(0,255,0),2) 
    new_frame_time = time.time()
    fps = 1/(new_frame_time - prev_frame_time) if prev_frame_time != 0 else 0
    prev_frame_time = new_frame_time

    cv2.putText(img,f"FPS: {int(fps)}", (20,40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0),2)

    cv2.imshow("People Detection", img)

    if cv2.waitKey(1)& 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()