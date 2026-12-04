import json, numpy as np
d=json.load(open('experiments/court_model_survey/results/pickleball_yolopose_benchmark.json',encoding='utf-8'))
recs=d['records']
print('total',len(recs))
print('\nTop geometry by line support:')
rows=[]
for r in recs:
    g=r.get('geometry')
    if not g: continue
    ls=(g.get('line_support') or {}).get('median_px')
    rows.append((ls if ls is not None else 999, r['selected_box_conf'] or 0, r.get('mean_keypoint_conf') or 0, r.get('valid_keypoints'), g.get('leave_one_out_error_px'), g.get('area_fraction'), g.get('convex'), r['image']))
for row in sorted(rows)[:20]:
    print(row)
print('\nPlausible geometry ignoring confidence gates:')
n=0
for r in recs:
    g=r.get('geometry') or {}
    if not g: continue
    ls=(g.get('line_support') or {}).get('median_px')
    if not g.get('convex'): continue
    if not (0.005 <= (g.get('area_fraction') or 0) <= 0.95): continue
    if g.get('leave_one_out_error_px') is None or g['leave_one_out_error_px']>20: continue
    if ls is None or ls>12: continue
    n+=1
    print(r['image'], 'box',r['selected_box_conf'],'kp',r['valid_keypoints'],'mean',r.get('mean_keypoint_conf'),'loo',g['leave_one_out_error_px'],'ls',ls,'area',g['area_fraction'])
print('plausible',n)
