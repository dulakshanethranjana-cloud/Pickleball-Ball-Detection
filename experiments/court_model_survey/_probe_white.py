import json, numpy as np, cv2, sys
sys.path.insert(0,'experiments/court_model_survey')
from common import read_image
from run_pickleball_yolopose import _line_support
names=['wikimedia__20251212_pickleball_pitch_poliforum_playa_del_carmen.jpg','wikimedia__Hunter_s_Pt_Community_Pk_td_2023-08-21_04.jpg','wikimedia__t_k_s_labda.jpg','wikimedia__Aerial_Pickleball_Courts.jpg','wikimedia__Outdoor_pickleball_courts.jpg','wikimedia__Parc_du_Pr_-Vert_terrains_de_pickleball.jpg','wikimedia__Harry_B._Anderson_Tennis_Center_-_Pickleball_Courts_1-3.jpg']
d=json.load(open('experiments/court_model_survey/results/tennis_baselines_benchmark.json',encoding='utf-8'))
by={r['image']:r for r in d['records']}
for name in names:
    img=read_image('data/court_lines/raw/images/'+name)
    hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
    print('\n',name)
    for lo in [(0,0,165,180,70,255),(0,0,190,180,55,255),(0,0,210,180,40,255)]:
        m=cv2.inRange(hsv,lo[:3],lo[3:])
        print(' thresh',lo,'white_frac',round(float(m.mean()/255),4))
    v=by[name]['models']['tennis_resnet50']; g=v['geometry']
    print(' current support',g['line_support'])
