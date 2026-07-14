from ultralytics import YOLO
import cv2
model=YOLO('models/best.pt')
cap=cv2.VideoCapture('videos/AOS.mp4')
while(1):
    ret,frame=cap.read()
    if not ret:
        break
    frame=cv2.resize(frame,(640,360))
    results=model(frame)
    result=results[0]
    boxes=result.boxes
    for box in boxes:
        x1,y1,x2,y2=map(int, box.xyxy[0])
        class_id=int(box.cls[0])
        class_name=result.names[class_id]
        confidence="%.2f"%box.conf[0]
        if 0.5>float(confidence):
            continue
        cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,255),2)
        cv2.putText(frame,class_name+' '+confidence,(x1,y1-10),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,255,0),2)
    cv2.imshow('Window',frame)
    if cv2.waitKey(1)&0xff==27:
        break
cap.release()
cv2.destroyAllWindows()

