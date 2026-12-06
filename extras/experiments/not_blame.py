"""For one saved view: how much of the positive text mask each Not prompt removes."""
import sys, os, types, importlib.util, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
pkg = types.ModuleType("s3"); pkg.__path__ = [ROOT]; sys.modules["s3"] = pkg
def load(n):
    sp = importlib.util.spec_from_file_location("s3." + n, os.path.join(ROOT, n + ".py"))
    m = importlib.util.module_from_spec(sp); sys.modules["s3." + n] = m; sp.loader.exec_module(m); return m
pngio = load("pngio"); comfy = load("comfy")
view, conf = sys.argv[1], float(sys.argv[2])
pos, neg = sys.argv[3].split(","), sys.argv[4].split(",")
data = open(view, "rb").read(); img = pngio.decode(data); h, w = img.shape[:2]
c = comfy.Client("http://127.0.0.1:8188")
up = c.upload_png(data, "blame.png", "splat_sam3/combo"); name = f'{up["subfolder"]}/{up["name"]}'
M = "sam3.1_multiplex_fp16.safetensors"
P = np.zeros((h, w), bool)
for p in pos:
    m = c.text_mask(name, p.strip(), conf, M, (w, h)); P |= m
    print(f"+ {p.strip()!r}: {int(m.sum())} px")
print("positive union:", int(P.sum()))
left = P.copy()
for q in neg:
    m = c.text_mask(name, q.strip(), conf, M, (w, h))
    print(f"- {q.strip()!r}: mask {int(m.sum())} px, removes {100.0 * (P & m).sum() / max(P.sum(), 1):.0f}% of the positive")
    left &= ~m
print(f"left after all Not prompts: {int(left.sum())} px ({100.0 * left.sum() / max(P.sum(), 1):.1f}%)")
