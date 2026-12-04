import numpy as np, cv2, pathlib
from ultralytics import YOLO
m=YOLO(r'experiments/court_model_survey/weights/pickleball_court_yolov8pose_best.pt')
names=['wikimedia__Aerial_Pickleball_Courts.jpg','wikimedia__Harry_B._Anderson_Tennis_Center_-_Pickleball_Courts_1-3.jpg','wikimedia__RR_Pickleball_Court_011624_01.jpg','wikimedia__Outdoor_blue_pickleball_court_brown_nets3.jpg','wikimedia__McKey_Park_pickleball_courts.jpg','wikimedia__Newport_Beach_Doubles_Shootout_Amateur_Play.jpg']
out=pathlib.Path('experiments/court_model_survey/overlays/pickleball_pose_smoke'); out.mkdir(parents=True,exist_ok=True)
for name in names:
    p=pathlib.Path('data/court_lines/raw/images')/name
    img=cv2.imdecode(np.fromfile(str(p),dtype=np.uint8),cv2.IMREAD_COLOR)
    r=m.predict(img, imgsz=640, conf=0.05, iou=0.5, max_det=5, verbose=False, device='cpu')[0]
    vis=img.copy()
    if r.boxes is not None and len(r.boxes):
        for bi in range(len(r.boxes)):
            x1,y1,x2,y2=r.boxes.xyxy[bi].cpu().numpy().round().astype(int)
            cv2.rectangle(vis,(x1,y1),(x2,y2),(255,0,255),2)
            cf=float(r.boxes.conf[bi]); cv2.putText(vis,f'box {cf:.2f}',(x1,max(0,y1-8)),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,0,255),2)
        kp=r.keypoints.xy.cpu().numpy(); kc=r.keypoints.conf.cpu().numpy()
        for bi in range(len(kp)):
            for i,(x,y) in enumerate(kp[bi]):
                c=float(kc[bi][i]); col=(0,255,0) if c>=0.5 else (0,165,255)
                cv2.circle(vis,(int(x),int(y)),6,col,-1)
                cv2.putText(vis,str(i),(int(x)+7,int(y)-6),cv2.FONT_HERSHEY_SIMPLEX,0.6,col,2)
    cv2.imencode('.jpg',vis)[1].tofile(str(out/name))
    print(name, 'boxes', 0 if r.boxes is None else len(r.boxes))
