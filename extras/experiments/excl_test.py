import sys, os, time, types, importlib.util, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
pkg = types.ModuleType("s3"); pkg.__path__ = [ROOT]; sys.modules["s3"] = pkg
def load(n):
    sp = importlib.util.spec_from_file_location("s3." + n, os.path.join(ROOT, n + ".py"))
    m = importlib.util.module_from_spec(sp); sys.modules["s3." + n] = m; sp.loader.exec_module(m); return m
pngio = load("pngio"); comfy = load("comfy"); core = load("core")
here = os.path.dirname(os.path.abspath(__file__))
d = np.load(os.path.join(here, os.environ.get("NPZ", "bike_leaves.npz")))
pos, col, alpha, scale, src = d["pos"], d["col"], d["alpha"], d["scale"], d["src"]
size = float((pos.max(0) - pos.min(0)).max())
client = comfy.Client("http://127.0.0.1:8188")
def run(tag, segs):
    cfg = {"views": core.make_views(8, [10.0, 40.0], True, 360.0, 71.6), "res": 1024, "depth_tol": 0.01 * size,
           "splat_px": 1, "render_alpha": 0.02, "confidence": 0.2, "min_frac": 0.2, "min_views": 3,
           "propagate": False, "others_negative": True, "model_path": "sam3.1_multiplex_fp16.safetensors",
           "run_id": "exclJ_" + tag, "grow": 3, "grow_touch": 0.02, "workdir": os.path.join(here, "exclJ_" + tag)}
    t = time.time()
    res = core.run_pipeline(pos, col, segs, client, cfg, scale=scale, alpha=alpha)
    lab = res["lab"]
    print("not_ignored", res.get("not_ignored"))
    print(tag, f"{time.time()-t:.0f}s", {s["name"]: int((lab == i).sum()) for i, s in enumerate(segs)},
          "of user-bike:", [int(((lab == i) & (src == 0)).sum()) for i in range(len(segs))],
          "of user-leaves:", [int(((lab == i) & (src == 1)).sum()) for i in range(len(segs))], flush=True)
    center = 0.5 * (pos.min(0) + pos.max(0))
    tiles = []
    for sel in (lab == 0, lab != 0):
        for az, el in ((71.6, 90.0), (161.6, 10.0)):
            v = core.render_view(pos[sel], col[sel], center, az, el, 700, 0.01 * size, 1, scale[sel], alpha[sel], 0.02)
            im = np.zeros((1000, 700, 3), np.uint8) + 200
            a = v["img"][:1000, :700, :3]; im[:a.shape[0], :a.shape[1]] = a
            tiles.append(im)
    open(os.path.join(here, f"exclJ_{tag}.png"), "wb").write(pngio.encode(np.concatenate(tiles, 1)))
S = lambda **k: dict({"pos_idx": [], "neg_idx": [], "exclude": []}, **k)
which = sys.argv[1:]
if "B" in which:
    run("B_leaves_not_bicycle", [S(name="leaves", mode="TEXT", prompts=["leaves"], exclude=["bicycle"])])
if "C" in which:
    run("C_bicycle", [S(name="bicycle", mode="TEXT", prompts=["bicycle"])])
if "N" in which:      # nutcracker: the user's crown prompt with a Not list that contains the crown's containers
    run("N_crown", [S(name="crown", mode="TEXT", prompts=["crown", "hat", "helmet"],
                      exclude=["body", "wall", "feet", "face", "uniform", "head", "hair"])])
