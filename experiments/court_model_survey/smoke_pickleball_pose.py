import numpy as np, cv2, json
from ultralytics import YOLO
m=YOLO(r'experiments/court_model_survey/weights/pickleball_court_yolov8pose_best.pt')
import pathlib
for name in ['wikimedia__Aerial_Pickleball_Courts.jpg','wikimedia__Outdoor_pickleball_courts.jpg','wikimedia__Pickleball_Court_Metairie_Louisiana_July_2025_-_1.jpg','wikimedia__Harry_B._Anderson_Tennis_Center_-_Pickleball_Courts_1-3.jpg']:
    p=pathlib.Path('data/court_lines/raw/images')/name
    data=np.fromfile(str(p),dtype=np.uint8); img=cv2.imdecode(data,cv2.IMREAD_COLOR)
    r=m.predict(img, imgsz=640, conf=0.10, iou=0.5, max_det=5, verbose=False, device='cpu')[0]
    print('===',name, img.shape)
    print('boxes', None if r.boxes is None else r.boxes.conf.cpu().numpy().round(3).tolist())
    if r.keypoints is not None and r.keypoints.xy is not None and len(r.keypoints.xy):
        print('kp conf', r.keypoints.conf.cpu().numpy().round(3).tolist())
        print('kp xy', r.keypoints.xy.cpu().numpy().round(1).tolist())
