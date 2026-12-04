import sys, numpy as np, cv2, torch
sys.path.insert(0, 'experiments/court_model_survey')
from run_tennis_baselines import BallTrackerNet, read_image
m=BallTrackerNet(15); m.load_state_dict(torch.load('experiments/court_model_survey/weights/tennis_court_detector_original.pth',map_location='cpu',weights_only=True)); m.eval()
imgs=['wikimedia__Harry_B._Anderson_Tennis_Center_-_Pickleball_Courts_1-3.jpg','wikimedia__Aerial_Pickleball_Courts.jpg']
for name in imgs:
    img=read_image('data/court_lines/raw/images/'+name)
    for size in [(640,360),(1280,720)]:
        for mode in ['bgr','rgb']:
            x=img if mode=='bgr' else cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
            inp=cv2.resize(x,size).astype(np.float32)/255.
            with torch.no_grad(): out=m(torch.from_numpy(inp.transpose(2,0,1)[None]))[0]
            p=torch.sigmoid(out).numpy()
            peaks=[round(float(p[i].max()),3) for i in range(15)]
            print(name[:40], size, mode, peaks)
