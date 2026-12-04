import json, pathlib, collections
root=pathlib.Path('data/court_lines/raw')
imgs=list((root/'images').glob('*'))
print('images',len(imgs))
for sub in ['labels','labels_assisted']:
    files=list((root/sub).glob('*.txt')) if (root/sub).exists() else []
    nonempty=[]; counts=collections.Counter(); polys=0
    for f in files:
        lines=[l for l in f.read_text(encoding='utf-8').splitlines() if l.strip()]
        if lines:
            nonempty.append(f.name)
            polys+=len(lines)
            for l in lines:
                counts[int(float(l.split()[0]))]+=1
    print(sub,'files',len(files),'nonempty',len(nonempty),'polygons',polys,'class_counts',dict(sorted(counts.items())))
rev=json.load(open(root/'review_status.json',encoding='utf-8'))
print('review',collections.Counter(v.get('status') for v in rev.values()))
print('reviewed',sum(1 for v in rev.values() if v.get('reviewed_at')))
print('accepted_class_counts', {k:rev[k].get('class_counts') for k in rev if rev[k].get('status')=='accepted'})
