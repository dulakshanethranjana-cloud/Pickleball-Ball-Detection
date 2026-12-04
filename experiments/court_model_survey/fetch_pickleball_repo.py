import base64, json, urllib.request, pathlib, hashlib
repo="mehmetertac/pickleball-court-detection"
files=["models/court_detector/best.pt","src/pickleball_court_detection/court.py","src/pickleball_court_detection/constants.py","src/pickleball_court_detection/config.py","src/pickleball_court_detection/geometry.py","src/pickleball_court_detection/infer.py","LICENSE","README.md"]
out=pathlib.Path("experiments/court_model_survey/vendor/pickleball_court_detection")
out.mkdir(parents=True,exist_ok=True)
for f in files:
    url=f"https://api.github.com/repos/{repo}/contents/{f}?ref=main"
    req=urllib.request.Request(url, headers={"User-Agent":"court-survey","Accept":"application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        d=json.load(r)
    data=base64.b64decode(d["content"])
    name=pathlib.Path(f).name
    dest=(out/"weights" if f.endswith(".pt") else out)/name
    if f=="models/court_detector/best.pt": dest=out/"weights"/name
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_bytes(data)
    print(f, len(data), hashlib.sha256(data).hexdigest(), flush=True)
