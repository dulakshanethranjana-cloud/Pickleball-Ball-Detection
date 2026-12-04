import base64, json, urllib.request, pathlib, hashlib
repo="mehmetertac/pickleball-court-detection"
def get(url):
    req=urllib.request.Request(url, headers={"User-Agent":"court-survey","Accept":"application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)
tree=get(f"https://api.github.com/repos/{repo}/git/trees/main?recursive=1")
sha=next(t["sha"] for t in tree["tree"] if t["path"]=="models/court_detector/best.pt")
print("blob sha",sha,flush=True)
d=get(f"https://api.github.com/repos/{repo}/git/blobs/{sha}")
data=base64.b64decode(d["content"])
dest=pathlib.Path("experiments/court_model_survey/weights/pickleball_court_yolov8pose_best.pt")
dest.parent.mkdir(parents=True,exist_ok=True)
dest.write_bytes(data)
print("bytes",len(data),"sha256",hashlib.sha256(data).hexdigest(),flush=True)
