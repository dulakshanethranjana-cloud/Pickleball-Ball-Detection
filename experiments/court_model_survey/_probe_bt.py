import sys, numpy as np, cv2, torch
sys.path.insert(0, 'experiments/court_model_survey')
from run_tennis_baselines import BallTrackerNet, read_image
m=BallTrackerNet(15); m.load_state_dict(torch.load('experiments/court_model_survey/weights/tennis_court_detector_original.pth',map_location='cpu',weights_only=True)); m.eval()
for name in ['wikimedia__Aerial_Pickleball_Courts.jpg','wikimedia__20251212_pickleball_pitch_poliforum_playa_del_carmen.jpg','wikimedia__Harry_B._Anderson_Tennis_Center_-_Pickleball_Courts_1-3.jpg']:
    img=read_image('data/court_lines/raw/images/'+name)
    inp=cv2.resize(img,(640,360)).astype(np.float32)/255.
    with torch.no_grad(): prob=torch.sigmoid(m(torch.from_numpy(inp.transpose(2,0,1)[None])))[0].numpy()
    print('==',name)
    for i in range(15):
        hm=prob[i]; y,x=np.unravel_index(hm.argmax(),hm.shape)
        print(i, 'peak',round(float(hm[y,x]),4),'at',x,y,'mean',round(float(hm.mean()),5))
