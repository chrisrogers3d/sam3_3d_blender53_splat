"""Time one text prompt on a saved view with and without mask refinement."""
import sys, os, time, types, importlib.util, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
pkg = types.ModuleType("s3"); pkg.__path__ = [ROOT]; sys.modules["s3"] = pkg
def load(n):
    sp = importlib.util.spec_from_file_location("s3." + n, os.path.join(ROOT, n + ".py"))
    m = importlib.util.module_from_spec(sp); sys.modules["s3." + n] = m; sp.loader.exec_module(m); return m
pngio = load("pngio"); comfy = load("comfy")
data = open(sys.argv[1], "rb").read()
img = pngio.decode(data); h, w = img.shape[:2]
M = "sam3.1_multiplex_fp16.safetensors"
base = None
for refine in (2, 0):
    c = comfy.Client("http://127.0.0.1:8188", refine=refine)
    up = c.upload_png(data, "time_not.png", "splat_sam3/combo")
    name = f'{up["subfolder"]}/{up["name"]}'
    for pr in sys.argv[2:]:
        t = time.time(); m = c.text_mask(name, pr, 0.2, M, (w, h)); dt = time.time() - t
        if refine == 2: base = base or {}; base[pr] = m
        iou = (m & base[pr]).sum() / max((m | base[pr]).sum(), 1)
        print(f"refine={refine} {pr!r}: {dt:.1f}s px={int(m.sum())} iou_vs_refined={iou:.3f}", flush=True)
