import sys, os, time, json, types, importlib.util, urllib.parse, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
pkg = types.ModuleType("s3"); pkg.__path__ = [ROOT]; sys.modules["s3"] = pkg
def load(n):
    sp = importlib.util.spec_from_file_location("s3." + n, os.path.join(ROOT, n + ".py"))
    m = importlib.util.module_from_spec(sp); sys.modules["s3." + n] = m; sp.loader.exec_module(m); return m
pngio = load("pngio"); comfy = load("comfy"); core = load("core")
here = os.path.dirname(os.path.abspath(__file__))
d = np.load(os.path.join(here, os.environ.get("NPZ", "bike_leaves.npz")))
pos, col, alpha, scale, src = d["pos"], d["col"], d["alpha"], d["scale"], d["src"]
n = len(pos)
NF, RES, EL = int(sys.argv[1]), 1024, 25.0
PROMPT, THR = sys.argv[2], float(sys.argv[3])
centre = 0.5 * (pos.min(0) + pos.max(0))
R = float(np.linalg.norm(pos - centre, axis=1).max())
size = float((pos.max(0) - pos.min(0)).max())
# invisible points on a sphere keep the framing identical in every frame
k = np.arange(400) + 0.5
phi, th = np.arccos(1 - 2 * k / 400), np.pi * (1 + 5 ** 0.5) * k
sph = centre + R * np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)
P = np.concatenate([pos, sph]).astype(pos.dtype); C = np.concatenate([col, np.zeros((400, 3), col.dtype)])
A = np.concatenate([alpha, np.zeros(400, alpha.dtype)]); S = np.concatenate([scale, np.zeros(400, scale.dtype)])
client = comfy.Client("http://127.0.0.1:8188", timeout=1800)
M = "sam3.1_multiplex_fp16.safetensors"
out = os.path.join(here, "video"); os.makedirs(out, exist_ok=True)
views, names = [], []
t = time.time()
for i in range(NF):
    v = core.render_view(P, C, centre, 360.0 * i / NF, EL, RES, 0.01 * size, 1, S, A, 0.02)
    img = np.zeros((RES, RES, 3), np.uint8) + 204
    a = v["img"][:RES, :RES]; img[:a.shape[0], :a.shape[1]] = a
    v["pix"], v["vis"] = v["pix"][:n], v["vis"][:n]; del v["img"]
    data = pngio.encode(img)
    open(os.path.join(out, f"f{i:03d}.png"), "wb").write(data)
    up = client.upload_png(data, f"f{i:03d}.png", "splat_sam3/video")
    names.append(f'{up["subfolder"]}/{up["name"]}'); views.append(v)
print("rendered", NF, f"{time.time()-t:.0f}s", "frame", views[0]["w"], views[0]["h"], flush=True)

def fetch(entry, node):
    ms = []
    for im in entry["outputs"][node]["images"]:
        q = urllib.parse.urlencode({"filename": im["filename"], "subfolder": im.get("subfolder", ""), "type": im.get("type", "output")})
        ms.append(pngio.to_gray(pngio.decode(client._req(f"/view?{q}"))) > 127)
    return ms

def to_view(m, v):
    return m[:v["h"], :v["w"]] if m.shape[0] >= v["h"] and m.shape[1] >= v["w"] else np.pad(m, ((0, max(0, v["h"]-m.shape[0])), (0, max(0, v["w"]-m.shape[1]))))[:v["h"], :v["w"]]

def video():
    wf = {"1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": M}},
          "10": {"class_type": "CLIPTextEncode", "inputs": {"text": PROMPT, "clip": ["1", 1]}}}
    prev = None
    for i, nm in enumerate(names):
        wf[f"L{i}"] = {"class_type": "LoadImage", "inputs": {"image": nm}}
        if prev is None:
            prev = [f"L{i}", 0]
        else:
            wf[f"B{i}"] = {"class_type": "ImageBatch", "inputs": {"image1": prev, "image2": [f"L{i}", 0]}}
            prev = [f"B{i}", 0]
    wf["3"] = {"class_type": "SAM3_VideoTrack", "inputs": {"images": prev, "model": ["1", 0], "conditioning": ["10", 0],
               "detection_threshold": THR, "max_objects": int(sys.argv[4]), "detect_interval": 1}}
    wf["4"] = {"class_type": "SAM3_TrackToMask", "inputs": {"track_data": ["3", 0], "object_indices": ""}}
    wf["5"] = {"class_type": "MaskToImage", "inputs": {"mask": ["4", 0]}}
    wf["6"] = {"class_type": "PreviewImage", "inputs": {"images": ["5", 0]}}
    return fetch(client.run(wf), "6")

def perframe():
    return [client.text_mask(nm, PROMPT, THR, M, (RES, RES)) for nm in names]

warm = (col[:, 0].astype(int) > col[:, 2].astype(int) * 1.35) & (col[:, 0] > 70)
res = {}
for tag, fn in (("video", video), ("perframe", perframe)):
    t = time.time()
    ms = fn()
    dt = time.time() - t
    masks = {(i, 0): to_view(m, views[i]) for i, m in enumerate(ms)}
    r = core.vote(n, views, masks, 1, 0.2, 3, [0.0])
    f = r["frac"][0]; seen = r["seen"] >= 3
    lab = r["lab"] == 0
    areas = np.array([m.sum() for m in ms], float)
    print(tag, f"{dt:.0f}s frames={len(ms)} labelled={int(lab.sum())} warm_share_in_label={warm[lab].mean():.3f} "
          f"(all {warm.mean():.3f}) ambiguous(0.2-0.8)={float(((f>0.2)&(f<0.8)&seen).sum())/max(seen.sum(),1):.3f} "
          f"mask_area cv={areas.std()/max(areas.mean(),1):.2f} empty_frames={int((areas==0).sum())}", flush=True)
    res[tag] = (ms, lab)
    np.save(os.path.join(out, f"lab_{tag}.npy"), lab)
# sheet: 6 frames x (video, perframe)
rows = []
for tag in ("video", "perframe"):
    tiles = []
    for i in range(0, NF, max(1, NF // 6))[:6]:
        rgb = pngio.decode(open(os.path.join(out, f"f{i:03d}.png"), "rb").read())[..., :3].astype(np.float32)
        m = res[tag][0][i]
        tl = rgb * 0.45; tl[m] = rgb[m] * 0.5 + np.array([255, 40, 200]) * 0.5
        tiles.append(tl[::2, ::2])
    rows.append(np.concatenate(tiles, 1))
open(os.path.join(here, os.environ.get("SHEET", "video_sheet.png")), "wb").write(pngio.encode(np.concatenate(rows, 0).astype(np.uint8)))
print("agree", float((res["video"][1] == res["perframe"][1]).mean()))
