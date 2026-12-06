"""Minimal ComfyUI HTTP client for SAM3 text and point segmentation (stdlib + numpy + PIL).

Two backends:
- NATIVE: ComfyUI's built-in SAM3 nodes (SAM3_Detect), no custom nodes. The model is a checkpoint
  in models/checkpoints, e.g. sam3.1_multiplex_fp16.safetensors from Comfy-Org/sam3.1.
- CUSTOM: ComfyUI-SAM3 (LoadSAM3Model, SAM3Grounding, SAM3PointCollector, SAM3Segmentation) and
  comfyui-blender-sam3-bridge (BlenderSAM3SaveMask), with models/sam3/sam3.pt.
"""
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

import numpy as np

from . import pngio

REQUIRED_NODES = {
    "NATIVE": ("SAM3_Detect", "CheckpointLoaderSimple", "CLIPTextEncode", "PrimitiveString",
               "MaskToImage", "PreviewImage"),
    "CUSTOM": ("LoadSAM3Model", "SAM3Grounding", "SAM3PointCollector",
               "SAM3Segmentation", "BlenderSAM3SaveMask"),
}


class ComfyError(RuntimeError):
    pass


class Client:
    def __init__(self, url, timeout=600.0, cancel=None, backend="NATIVE", refine=2, max_det=100,
                 text_refine=0):
        self.url = url.rstrip("/")
        self.backend = backend
        self.refine = int(refine)       # NATIVE: SAM decoder refinement passes
        self.max_det = int(max_det)     # NATIVE: objects kept per text prompt
        self.text_refine = int(text_refine)   # NATIVE: refinement passes for text prompts
        self.cid = str(uuid.uuid4())
        self.timeout = timeout
        self.cancel = cancel

    # -------------------------------------------------------------- http
    def _req(self, path, data=None, headers=None, timeout=30):
        req = urllib.request.Request(self.url + path, data=data, headers=headers or {},
                                     method="POST" if data is not None else "GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            raise ComfyError(f"{path}: HTTP {e.code} {e.read()[:400].decode(errors='replace')}") from e
        except urllib.error.URLError as e:
            raise ComfyError(f"ComfyUI not reachable at {self.url} ({e.reason})") from e

    def checkpoints(self):
        """Checkpoint names ComfyUI can load (NATIVE backend)."""
        info = json.loads(self._req("/object_info/CheckpointLoaderSimple", timeout=10))
        try:
            opt = info["CheckpointLoaderSimple"]["input"]["required"]["ckpt_name"]
            return list(opt[0] if isinstance(opt[0], list) else opt[1].get("options", []))
        except (KeyError, IndexError, AttributeError):
            return []

    def check(self):
        """Returns list of missing node types (empty = ready)."""
        json.loads(self._req("/system_stats", timeout=5))
        missing = []
        for n in REQUIRED_NODES[self.backend]:
            info = json.loads(self._req(f"/object_info/{n}", timeout=10))
            if n not in info:
                missing.append(n)
        return missing

    def upload_png(self, data, filename, subfolder=""):
        b = uuid.uuid4().hex
        body = (f"--{b}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{filename}\"\r\n"
                f"Content-Type: image/png\r\n\r\n").encode() + data + b"\r\n"
        for k, v in (("subfolder", subfolder), ("overwrite", "true")):
            body += f"--{b}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
        body += f"--{b}--\r\n".encode()
        return json.loads(self._req("/upload/image", body,
                                    {"Content-Type": f"multipart/form-data; boundary={b}"}))

    def run(self, wf):
        pid = json.loads(self._req("/prompt", json.dumps({"client_id": self.cid, "prompt": wf}).encode(),
                                   {"Content-Type": "application/json"}))["prompt_id"]
        t0 = time.time()
        while time.time() - t0 < self.timeout:
            if self.cancel is not None and self.cancel():
                try:
                    self._req("/interrupt", b"{}", {"Content-Type": "application/json"})
                except ComfyError:
                    pass
                raise ComfyError("cancelled")
            h = json.loads(self._req(f"/history/{pid}"))
            if pid in h:
                st = h[pid].get("status", {})
                if st.get("status_str") == "error":
                    msgs = [m for m in st.get("messages", []) if m and m[0] == "execution_error"]
                    detail = msgs[0][1].get("exception_message", "") if msgs else st.get("messages")
                    raise ComfyError(f"workflow failed: {detail}")
                if st.get("completed"):
                    return h[pid]
            time.sleep(0.3)
        raise ComfyError(f"timed out after {self.timeout:.0f}s")

    def _masks(self, entry, node, size):
        out = entry.get("outputs", {}).get(node, {})
        m = np.zeros((size[1], size[0]), bool)
        for im in out.get("images", []):
            q = urllib.parse.urlencode({"filename": im["filename"], "subfolder": im.get("subfolder", ""),
                                        "type": im.get("type", "output")})
            a = pngio.to_gray(pngio.decode(self._req(f"/view?{q}")))
            m |= pngio.resize_nearest(a, size[0], size[1]) > 127
        return m

    # -------------------------------------------------------------- sam3
    def _native(self, image, model, extra, detect):
        """SAM3_Detect on one image; the mask comes back through MaskToImage + PreviewImage."""
        wf = {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": model}},
            "2": {"class_type": "LoadImage", "inputs": {"image": image}},
            "3": {"class_type": "SAM3_Detect", "inputs": dict(
                {"model": ["1", 0], "image": ["2", 0], "threshold": 0.5,
                 "refine_iterations": self.refine, "individual_masks": False}, **detect)},
            "4": {"class_type": "MaskToImage", "inputs": {"mask": ["3", 0]}},
            "5": {"class_type": "PreviewImage", "inputs": {"images": ["4", 0]}},
        }
        wf.update(extra)
        return wf

    def text_mask(self, image, prompt, confidence, model_path, size):
        if self.backend == "NATIVE":
            # the native text encoder keeps 1 detection per prompt unless it ends in ":N"
            text = prompt.replace(",", " ").strip()
            if not re.search(r":\s*[\d.]+\s*$", text):
                text = f"{text}:{self.max_det}"
            wf = self._native(image, model_path,
                              {"10": {"class_type": "CLIPTextEncode", "inputs": {"text": text, "clip": ["1", 1]}}},
                              {"conditioning": ["10", 0], "threshold": float(confidence),
                               # refinement runs per detection: ~10 s for a prompt with many hits
                               # against 0.7 s, for a mask that is 99.5% the same
                               "refine_iterations": self.text_refine})
            return self._masks(self.run(wf), "5", size)
        wf = {
            "1": {"class_type": "LoadSAM3Model", "inputs": {"model_path": model_path}},
            "2": {"class_type": "LoadImage", "inputs": {"image": image}},
            "3": {"class_type": "SAM3Grounding", "inputs": {
                "sam3_model": ["1", 0], "image": ["2", 0], "confidence_threshold": float(confidence),
                "text_prompt": prompt, "max_detections": -1}},
            "4": {"class_type": "BlenderSAM3SaveMask", "inputs": {
                "masks": ["3", 0], "scores_json": ["3", 3], "boxes_json": ["3", 2],
                "filename_prefix": "splat_sam3/text"}},
        }
        return self._masks(self.run(wf), "4", size)

    def point_mask(self, image, pos_xy, neg_xy, model_path, size):
        """pos_xy / neg_xy: pixel coordinates [[x, y], ...]."""
        if self.backend == "NATIVE":
            extra, detect = {}, {}
            for nid, key, pts in (("10", "positive_coords", pos_xy), ("11", "negative_coords", neg_xy)):
                if len(pts):
                    extra[nid] = {"class_type": "PrimitiveString", "inputs": {
                        "value": json.dumps([{"x": float(x), "y": float(y)} for x, y in pts])}}
                    detect[key] = [nid, 0]
            return self._masks(self.run(self._native(image, model_path, extra, detect)), "5", size)
        wf = {
            "1": {"class_type": "LoadSAM3Model", "inputs": {"model_path": model_path}},
            "2": {"class_type": "LoadImage", "inputs": {"image": image}},
            "3": {"class_type": "SAM3PointCollector", "inputs": {
                "image": ["2", 0], "points_store": "{}",
                "coordinates": json.dumps([{"x": float(x), "y": float(y)} for x, y in pos_xy]),
                "neg_coordinates": json.dumps([{"x": float(x), "y": float(y)} for x, y in neg_xy])}},
            "4": {"class_type": "SAM3Segmentation", "inputs": {
                "sam3_model": ["1", 0], "image": ["2", 0],
                "positive_points": ["3", 0], "negative_points": ["3", 1],
                "refinement_iterations": 0, "use_multimask": len(pos_xy) == 1,
                "output_best_mask": True, "offload_model": False}},
            "5": {"class_type": "BlenderSAM3SaveMask", "inputs": {
                "masks": ["4", 0], "scores_json": ["4", 4], "boxes_json": ["4", 3],
                "filename_prefix": "splat_sam3/points"}},
        }
        return self._masks(self.run(wf), "5", size)
