"""Getting splats out: move them into another frame and write a standard 3DGS PLY or a USD
file with OpenUSD's ParticleField3DGaussianSplat prims.

Pure numpy, no bpy; write_usd() also needs the pxr module (bundled with Blender).
convert() hands a PLY to an outside program for formats this module does not write (SOG). A splat set is a dict of arrays:
  pos (n,3)  dc (n,3) SH DC term  alpha (n,) 0..1  scale (n,3) linear sigma
  rot (n,4) w x y z  sh (n,k,3) higher SH coefficients, k = 0, 3, 8 or 15

transform() applies a rotation, uniform scale and translation to all of it, including the
view-dependent color: the SH coefficients are rotated with the splats, so a turned object
keeps its highlights on the right side.
"""
import os
import shlex
import shutil
import subprocess

import numpy as np

from . import plyio

# Converter for formats written by an outside program. The add-on does not depend on it: the
# command only runs when the user exports one of those formats. {input} is a standard 3DGS
# PLY, {output} the file to write; splat-transform picks the format from its extension.
CONVERT_COMMAND = "npx --yes @playcanvas/splat-transform@latest -w {input} {output}"
CONVERT_HELP = ("Install Node.js 22 or later (https://nodejs.org), or set another command in the "
                "add-on preferences")

# World (Blender, Z up) -> file frame, by the file's up axis. All are rotations.
UP = {
    "-Y": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], np.float64),    # 3DGS / COLMAP: Y points down
    "Y": np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], np.float64),
    "Z": np.eye(3),
}

_C1 = 0.4886025119029199
_C2 = (1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396)
_C3 = (-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154,
       -0.4570457994644658, 1.445305721320277, -0.5900435899266435)


def sh_basis(d):
    """Real SH basis of bands 1 to 3 at unit directions d (n,3), in the 3DGS order: (n,15)."""
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    xx, yy, zz = x * x, y * y, z * z
    return np.stack([
        -_C1 * y, _C1 * z, -_C1 * x,
        _C2[0] * x * y, _C2[1] * y * z, _C2[2] * (2 * zz - xx - yy), _C2[3] * x * z, _C2[4] * (xx - yy),
        _C3[0] * y * (3 * xx - yy), _C3[1] * x * y * z, _C3[2] * y * (4 * zz - xx - yy),
        _C3[3] * z * (2 * zz - 3 * xx - 3 * yy), _C3[4] * x * (4 * zz - xx - yy),
        _C3[5] * z * (xx - yy), _C3[6] * x * (xx - 3 * yy)], axis=1)


def sh_rotation(R):
    """15x15 matrix M with c' = M @ c: the coefficients of f'(d) = f(R^-1 d) for bands 1 to 3.
    Solved from the basis at fixed directions; exact up to rounding because rotations keep
    each band to itself."""
    rng = np.random.default_rng(7)
    d = rng.normal(size=(256, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    M = np.linalg.pinv(sh_basis(d)) @ sh_basis(d @ R)
    for a, b in ((0, 3), (3, 8), (8, 15)):          # zero the rounding noise between bands
        M[a:b, :a] = 0
        M[a:b, b:] = 0
    return M


def _quat(R):
    """Rotation matrix -> quaternion w x y z."""
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
        q = [0.0] * 4
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    return np.array(q, np.float64)


def _quat_mul(a, b):
    """a (4,) times b (n,4), w x y z."""
    w, x, y, z = a
    bw, bx, by, bz = b.T
    return np.stack([w * bw - x * bx - y * by - z * bz, w * bx + x * bw + y * bz - z * by,
                     w * by - x * bz + y * bw + z * bx, w * bz + x * by - y * bx + z * bw], axis=1)


def split(T):
    """4x4 matrix -> (uniform scale, rotation 3x3, translation). ValueError when the matrix
    shears, mirrors or scales the axes differently: a Gaussian cannot follow that exactly."""
    L = np.asarray(T, np.float64)[:3, :3]
    det = np.linalg.det(L)
    if det <= 0:
        raise ValueError("the transform mirrors the object (negative scale)")
    s = det ** (1.0 / 3.0)
    R = L / s
    if np.abs(R @ R.T - np.eye(3)).max() > 1e-3:
        raise ValueError("the object is scaled differently along its axes, or sheared")
    return s, R, np.asarray(T, np.float64)[:3, 3]


def transform(a, T):
    """A new splat set moved by the 4x4 matrix T."""
    s, R, t = split(T)
    out = dict(a)
    out["pos"] = (a["pos"].astype(np.float64) @ R.T * s + t).astype(np.float32)
    out["scale"] = (a["scale"] * s).astype(np.float32)
    if np.abs(R - np.eye(3)).max() > 1e-7:
        q = a["rot"].astype(np.float64)
        q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-30)
        out["rot"] = _quat_mul(_quat(R), q).astype(np.float32)
        k = a["sh"].shape[1]
        if k:
            out["sh"] = np.einsum("ij,njc->nic", sh_rotation(R)[:k, :k], a["sh"].astype(np.float64)).astype(np.float32)
    return out


def merge(sets):
    """One splat set from several; missing SH bands are filled with zeros."""
    k = max(a["sh"].shape[1] for a in sets)
    out = {key: np.concatenate([a[key] for a in sets]) for key in ("pos", "dc", "alpha", "scale", "rot")}
    out["sh"] = np.concatenate([np.pad(a["sh"], ((0, 0), (0, k - a["sh"].shape[1]), (0, 0))) for a in sets])
    return out


def write_ply(path, a, sh=True):
    """Write a splat set as a standard 3DGS PLY. sh=False leaves the view-dependent color out."""
    n = len(a["pos"])
    k = a["sh"].shape[1] if sh else 0
    props = (["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"] + [f"f_rest_{i}" for i in range(3 * k)]
             + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"])
    t = np.zeros(n, np.dtype([(p, "<f4") for p in props]))
    for i, c in enumerate("xyz"):
        t[c] = a["pos"][:, i]
    for i in range(3):
        t[f"f_dc_{i}"] = a["dc"][:, i]
        t[f"scale_{i}"] = np.log(np.maximum(a["scale"][:, i], 1e-30))
    for ch in range(3):                                 # channel-major: all R, then G, then B
        for j in range(k):
            t[f"f_rest_{ch * k + j}"] = a["sh"][:, j, ch]
    al = np.clip(a["alpha"].astype(np.float64), 1e-7, 1 - 1e-7)
    t["opacity"] = np.log(al / (1 - al))
    for i in range(4):
        t[f"rot_{i}"] = a["rot"][:, i]
    header = [b"ply", b"format binary_little_endian 1.0", b"element vertex %d" % n]
    header += [b"property float " + p.encode() for p in props] + [b"end_header"]
    plyio.write(path, plyio.Splats(header, [("vertex", t)]))
    return n


def write_usd(path, items, sh=True):
    """Write splat sets as UsdVol ParticleField3DGaussianSplat prims, one per item, under
    /World. items: [(name, splat set, 4x4 matrix or None)]; the matrix becomes the prim's
    transform. The stage is Z up, in meters. Needs OpenUSD 26.03 or later.

    Layout, as Blender 5.3 reads it back: scales and opacities are linear, orientations are
    quaternions, and every splat has (degree + 1)^2 SH coefficients in a row, DC first."""
    from pxr import Gf, Usd, UsdGeom, UsdVol, Vt
    if not hasattr(UsdVol, "ParticleField3DGaussianSplat"):
        raise RuntimeError("this USD library has no Gaussian splat schema (needs OpenUSD 26.03 or later)")
    stage = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    used, total = set(), 0
    for name, a, matrix in items:
        base = _identifier(name)
        prim_name, i = base, 1
        while prim_name in used:
            i += 1
            prim_name = "%s_%d" % (base, i)
        used.add(prim_name)
        splat = UsdVol.ParticleField3DGaussianSplat.Define(stage, "/World/" + prim_name)
        prim = splat.GetPrim()
        n = len(a["pos"])
        k = a["sh"].shape[1] if sh else 0
        degree = {0: 0, 3: 1, 8: 2, 15: 3}[k]
        q = a["rot"].astype(np.float64)
        q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-30)
        coef = np.concatenate([a["dc"][:, None, :], a["sh"][:, :k, :]], axis=1).reshape(-1, 3)
        pos = np.ascontiguousarray(a["pos"], np.float32)
        prim.GetAttribute("positions").Set(Vt.Vec3fArray.FromNumpy(pos))
        prim.GetAttribute("orientations").Set(Vt.QuatfArray.FromNumpy(np.ascontiguousarray(q[:, [1, 2, 3, 0]], np.float32)))
        prim.GetAttribute("scales").Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(a["scale"], np.float32)))
        prim.GetAttribute("opacities").Set(Vt.FloatArray.FromNumpy(np.ascontiguousarray(a["alpha"], np.float32)))
        prim.GetAttribute("radiance:sphericalHarmonicsDegree").Set(degree)
        prim.GetAttribute("radiance:sphericalHarmonicsCoefficients").Set(
            Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(coef, np.float32)))
        if n:
            r = 3.0 * a["scale"].max(axis=1, keepdims=True)         # a splat reaches about 3 sigma
            prim.GetAttribute("extent").Set(Vt.Vec3fArray.FromNumpy(
                np.array([(pos - r).min(axis=0), (pos + r).max(axis=0)], np.float32)))
        if matrix is not None:
            UsdGeom.Xformable(prim).AddTransformOp().Set(Gf.Matrix4d(*np.asarray(matrix, np.float64).T.ravel()))
        total += n
    stage.GetRootLayer().Save()
    return total


def _identifier(name):
    out = "".join(c if c.isalnum() or c == "_" else "_" for c in name) or "splat"
    return "_" + out if out[0].isdigit() else out


def convert(command, src, dst, timeout=None):
    """Run the converter command on the PLY src to make dst. The command is a template with
    {input} and {output}. Returns the program's output text. Raises FileNotFoundError when
    the program is not installed and RuntimeError when it fails or writes nothing."""
    args = shlex.split(command, posix=os.name != "nt")
    if os.name == "nt":
        args = [a[1:-1] if len(a) > 1 and a[0] == a[-1] and a[0] in "\"'" else a for a in args]
    if not args or not any("{input}" in a for a in args) or not any("{output}" in a for a in args):
        raise RuntimeError("the converter command needs {input} and {output} in it")
    exe = shutil.which(args[0])
    if exe is None:
        raise FileNotFoundError("'%s' was not found. %s" % (args[0], CONVERT_HELP))
    args = [exe] + [a.replace("{input}", str(src)).replace("{output}", str(dst)) for a in args[1:]]
    if os.path.exists(dst):
        os.remove(dst)
    try:
        r = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=timeout, stdin=subprocess.DEVNULL,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired:
        if os.path.exists(dst):
            os.remove(dst)
        raise RuntimeError("the converter did not finish in %d s" % timeout)
    out = (r.stdout or "") + (r.stderr or "")
    if r.returncode != 0 and os.path.exists(dst):
        os.remove(dst)                              # do not leave a half-written file
    if r.returncode != 0 or not os.path.exists(dst):
        tail = " | ".join(line.strip() for line in out.strip().splitlines()[-4:]) or "no output"
        raise RuntimeError("the converter failed (exit code %d): %s" % (r.returncode, tail))
    return out
