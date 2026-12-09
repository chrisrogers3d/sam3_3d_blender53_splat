"""Gaussian splat PLY read/write, numpy only (no bpy).

The standard 3D Gaussian Splatting layout: binary little endian, one `vertex` element with
x y z, optional nx ny nz, f_dc_0..2, f_rest_* (0, 9, 24 or 45 of them: SH bands 0 to 3),
opacity, scale_0..2, rot_0..3. Conventions:
  opacity   stored as a logit, alpha = sigmoid(opacity)
  scale     stored as log, sigma = exp(scale)
  f_rest    channel-major: all R coefficients, then all G, then all B
  rot       w x y z, not necessarily normalized
The whole table is kept as a numpy structured array, so properties this module does not
interpret (normals, extra channels) and other elements survive a read/write unchanged.
Compressed (SuperSplat .compressed.ply), ASCII and big endian files are not supported.
"""
import numpy as np

SH_C0 = 0.28209479177387814

_TYPES = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "<i2", "int16": "<i2",
          "ushort": "<u2", "uint16": "<u2", "int": "<i4", "int32": "<i4", "uint": "<u4",
          "uint32": "<u4", "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8"}


class Splats:
    """A PLY file in memory: header lines (bytes, without newline), and per element a name and a
    structured array. `data` is the vertex table."""

    def __init__(self, header, elements):
        self.header = header
        self.elements = elements            # [(name, structured array)]

    @property
    def data(self):
        return next(a for name, a in self.elements if name == "vertex")

    def __len__(self):
        return len(self.data)

    @property
    def names(self):
        return self.data.dtype.names

    def rest_names(self):
        k = sorted(int(n[7:]) for n in self.names if n.startswith("f_rest_"))
        return [f"f_rest_{i}" for i in k]

    def sh_bands(self):
        """Highest SH band stored (0..3), from the number of f_rest properties."""
        return {0: 0, 9: 1, 24: 2, 45: 3}.get(len(self.rest_names()), -1)

    # ------------------------------------------------------------ what the pipeline reads
    def positions(self):
        d = self.data
        return np.stack([d["x"], d["y"], d["z"]], axis=1).astype(np.float64)

    def dc(self):
        d = self.data
        return np.stack([d["f_dc_0"], d["f_dc_1"], d["f_dc_2"]], axis=1).astype(np.float32)

    def colors(self):
        """Displayed color as uint8 rgb: 0.5 + SH_C0 * DC."""
        return (np.clip(0.5 + SH_C0 * self.dc(), 0.0, 1.0) * 255).astype(np.uint8)

    def alpha(self):
        if "opacity" not in self.names:         # splat-transform's "linear" PLY, or no opacity at all
            if "opacity_linear" in self.names:
                return np.clip(self.data["opacity_linear"], 0.0, 1.0).astype(np.float32)
            return np.ones(len(self), np.float32)
        return (1.0 / (1.0 + np.exp(-self.data["opacity"].astype(np.float64)))).astype(np.float32)

    def footprint(self):
        """Per-splat size: geometric mean of the two largest axes of exp(scale), like
        splatio.splat_arrays (no object scale here: the up-axis change is a rotation). None
        without scale properties."""
        if not all(f"scale_{i}" in self.names for i in range(3)):
            return None
        d = self.data
        s = np.sort(np.exp(np.stack([d[f"scale_{i}"] for i in range(3)], axis=1).astype(np.float64)), axis=1)
        return np.sqrt(s[:, 1] * s[:, 2]).astype(np.float32)

    # ------------------------------------------------------------ edits
    def take(self, rows):
        """New Splats with the vertex rows `rows` (bool mask or indices, repeats allowed)."""
        return Splats(list(self.header), [(n, a[rows] if n == "vertex" else a) for n, a in self.elements])

    def set_positions(self, rows, xyz):
        d = self.data
        for i, c in enumerate("xyz"):
            d[c][rows] = xyz[:, i]

    def scale_color(self, rows, gain):
        """Multiply the displayed color (0.5 + SH_C0 * DC) and the higher SH bands of `rows` by
        gain (k,3), like the addon's Fill Ground."""
        d = self.data
        rest = self.rest_names()
        m = len(rest) // 3
        for ch in range(3):
            g = gain[:, ch]
            f = f"f_dc_{ch}"
            d[f][rows] = ((0.5 + SH_C0 * d[f][rows]) * g - 0.5) / SH_C0
            for name in rest[ch * m:(ch + 1) * m]:
                d[name][rows] = d[name][rows] * g


def read(path):
    with open(path, "rb") as fh:
        buf = fh.read()
    end = buf.find(b"end_header")
    if not buf.startswith(b"ply") or end < 0:
        raise ValueError(f"{path}: not a PLY file")
    stop = buf.index(b"\n", end) + 1
    header = buf[:stop].split(b"\n")[:-1]
    elements, fmt = [], None
    for line in header:
        w = line.strip().split()
        if not w:
            continue
        if w[0] == b"format":
            fmt = w[1].decode()
        elif w[0] == b"element":
            elements.append([w[1].decode(), int(w[2]), []])
        elif w[0] == b"property":
            if w[1] == b"list":
                raise ValueError(f"{path}: list properties are not supported (a mesh, not a splat?)")
            t = _TYPES.get(w[1].decode())
            if t is None or not elements:
                raise ValueError(f"{path}: unexpected header line {line!r}")
            elements[-1][2].append((w[2].decode(), t))
    if fmt != "binary_little_endian":
        raise ValueError(f"{path}: format {fmt} is not supported (binary_little_endian only)")
    if any(e[0] == "chunk" for e in elements):
        raise ValueError(f"{path}: compressed PLY (SuperSplat) is not supported; decompress it first")
    if not any(e[0] == "vertex" for e in elements):
        raise ValueError(f"{path}: no vertex element")
    out, off = [], stop
    for name, count, props in elements:
        dt = np.dtype(props)
        if off + count * dt.itemsize > len(buf):
            raise ValueError(f"{path}: file is truncated")
        out.append((name, np.frombuffer(buf, dt, count, off).copy()))
        off += count * dt.itemsize
    s = Splats(header, out)
    for need in ("x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2"):
        if need not in s.names:
            raise ValueError(f"{path}: no '{need}' property: not a Gaussian splat PLY")
    if s.sh_bands() < 0:
        raise ValueError(f"{path}: {len(s.rest_names())} f_rest properties, expected 0, 9, 24 or 45")
    return s


def write(path, s):
    """Write s with its original header; only the element counts are updated."""
    counts = {n: len(a) for n, a in s.elements}
    lines = []
    for line in s.header:
        w = line.split()
        if len(w) == 3 and w[0] == b"element" and w[1].decode() in counts:
            cr = b"\r" if line.endswith(b"\r") else b""
            line = b"element " + w[1] + b" " + str(counts[w[1].decode()]).encode() + cr
        lines.append(line)
    with open(path, "wb") as fh:
        fh.write(b"\n".join(lines) + b"\n")
        for _, a in s.elements:
            np.ascontiguousarray(a).tofile(fh)
