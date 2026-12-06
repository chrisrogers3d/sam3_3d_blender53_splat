import sys, os, types, importlib.util, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
pkg = types.ModuleType("s3"); pkg.__path__ = [ROOT]; sys.modules["s3"] = pkg
def load(n):
    sp = importlib.util.spec_from_file_location("s3." + n, os.path.join(ROOT, n + ".py"))
    m = importlib.util.module_from_spec(sp); sys.modules["s3." + n] = m; sp.loader.exec_module(m); return m
pngio = load("pngio"); comfy = load("comfy")
run = sys.argv[1]; vi = int(sys.argv[2])
data = open(os.path.join(run, f"view_{vi:02d}.png"), "rb").read()
img = pngio.decode(data); h, w = img.shape[:2]
print("size", w, h)
c = comfy.Client("http://127.0.0.1:8188")
up = c.upload_png(data, f"combo_{vi}.png", "splat_sam3/combo")
name = f'{up["subfolder"]}/{up["name"]}'
M = "sam3.1_multiplex_fp16.safetensors"
out = {}
out["leaves"] = c.text_mask(name, "leaves", 0.5, M, (w, h))
for t in ("brake disc", "wheel spokes", "bicycle"):
    out[t] = c.text_mask(name, t, 0.5, M, (w, h))
pts = eval(sys.argv[3])
out["click"] = c.point_mask(name, pts, [], M, (w, h))
out["click1"] = c.point_mask(name, pts[:1], [], M, (w, h))
rgb = img[..., :3].astype(np.float32)
tiles = [rgb]
for k, m in out.items():
    print(k, int(m.sum()), "overlap leaves", int((m & out["leaves"]).sum()))
    t = rgb * 0.35; t[m] = rgb[m] * 0.5 + np.array([255, 40, 200]) * 0.5; tiles.append(t)
sheet = np.concatenate(tiles, 1).astype(np.uint8)
open(sys.argv[4], "wb").write(pngio.encode(sheet))
