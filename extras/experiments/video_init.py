import sys, os, types, importlib.util, urllib.parse, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
pkg = types.ModuleType("s3"); pkg.__path__ = [ROOT]; sys.modules["s3"] = pkg
def load(n):
    sp = importlib.util.spec_from_file_location("s3." + n, os.path.join(ROOT, n + ".py"))
    m = importlib.util.module_from_spec(sp); sys.modules["s3." + n] = m; sp.loader.exec_module(m); return m
pngio = load("pngio"); comfy = load("comfy")
here = os.path.dirname(os.path.abspath(__file__))
client = comfy.Client("http://127.0.0.1:8188", timeout=1800)
M = "sam3.1_multiplex_fp16.safetensors"; NF = 48; START = int(sys.argv[1])
order = [(START + i) % NF for i in range(NF)]
wf = {"1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": M}},
      "10": {"class_type": "CLIPTextEncode", "inputs": {"text": "bicycle:1", "clip": ["1", 1]}},
      "11": {"class_type": "CLIPTextEncode", "inputs": {"text": "leaves:100", "clip": ["1", 1]}}}
prev = None
for k, i in enumerate(order):
    wf[f"L{k}"] = {"class_type": "LoadImage", "inputs": {"image": f"splat_sam3/video/f{i:03d}.png"}}
    if prev is None: prev = [f"L{k}", 0]
    else:
        wf[f"B{k}"] = {"class_type": "ImageBatch", "inputs": {"image1": prev, "image2": [f"L{k}", 0]}}; prev = [f"B{k}", 0]
det = {"model": ["1", 0], "image": ["L0", 0], "refine_iterations": 2, "individual_masks": False}
wf["20"] = {"class_type": "SAM3_Detect", "inputs": dict(det, conditioning=["10", 0], threshold=0.5)}
wf["21"] = {"class_type": "SAM3_Detect", "inputs": dict(det, conditioning=["11", 0], threshold=0.2)}
wf["22"] = {"class_type": "MaskComposite", "inputs": {"destination": ["20", 0], "source": ["21", 0], "x": 0, "y": 0, "operation": "subtract"}}
wf["3"] = {"class_type": "SAM3_VideoTrack", "inputs": {"images": prev, "model": ["1", 0], "initial_mask": ["22", 0],
           "detection_threshold": 0.5, "max_objects": 1, "detect_interval": 1}}
wf["4"] = {"class_type": "SAM3_TrackToMask", "inputs": {"track_data": ["3", 0], "object_indices": ""}}
wf["5"] = {"class_type": "MaskToImage", "inputs": {"mask": ["4", 0]}}
wf["6"] = {"class_type": "PreviewImage", "inputs": {"images": ["5", 0]}}
e = client.run(wf)
tiles = []
ims = e["outputs"]["6"]["images"]
for k in range(0, NF, 6):
    im = ims[k]
    q = urllib.parse.urlencode({"filename": im["filename"], "subfolder": im.get("subfolder", ""), "type": im.get("type", "output")})
    m = pngio.to_gray(pngio.decode(client._req(f"/view?{q}"))) > 127
    rgb = pngio.decode(open(os.path.join(here, "video", f"f{order[k]:03d}.png"), "rb").read())[..., :3].astype(np.float32)
    t = rgb * 0.45; t[m] = rgb[m] * 0.5 + np.array([255, 40, 200]) * 0.5
    tiles.append(t[::2, ::2])
open(os.path.join(here, "video_init_sheet.png"), "wb").write(pngio.encode(np.concatenate([np.concatenate(tiles[:4], 1), np.concatenate(tiles[4:8], 1)], 0).astype(np.uint8)))
print("ok", len(ims))
