"""Tiny 8-bit PNG encode/decode with numpy + zlib (Blender's bundled Python has no PIL)."""
import struct
import zlib

import numpy as np

_SIG = b"\x89PNG\r\n\x1a\n"
_CH = {0: 1, 2: 3, 4: 2, 6: 4}


def _chunk(t, data):
    return struct.pack(">I", len(data)) + t + data + struct.pack(">I", zlib.crc32(t + data) & 0xFFFFFFFF)


def encode(img):
    """uint8 (h, w) gray or (h, w, 3|4) -> PNG bytes."""
    a = np.ascontiguousarray(img, np.uint8)
    if a.ndim == 2:
        a = a[:, :, None]
    h, w, c = a.shape
    ct = {1: 0, 2: 4, 3: 2, 4: 6}[c]
    raw = np.zeros((h, 1 + w * c), np.uint8)       # filter byte 0 per row
    raw[:, 1:] = a.reshape(h, w * c)
    return (_SIG + _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, ct, 0, 0, 0))
            + _chunk(b"IDAT", zlib.compress(raw.tobytes(), 1)) + _chunk(b"IEND", b""))


def decode(data):
    """PNG bytes -> uint8 (h, w, channels). 8-bit, non-interlaced, gray/rgb(a)."""
    if data[:8] != _SIG:
        raise ValueError("not a PNG")
    i, idat, plte = 8, [], None
    while i < len(data):
        n, t = struct.unpack(">I4s", data[i:i + 8])
        body = data[i + 8:i + 8 + n]
        if t == b"IHDR":
            w, h, depth, ct, _, _, il = struct.unpack(">IIBBBBB", body)
        elif t == b"PLTE":
            plte = np.frombuffer(body, np.uint8).reshape(-1, 3)
        elif t == b"IDAT":
            idat.append(body)
        elif t == b"IEND":
            break
        i += 12 + n
    if depth != 8 or il != 0 or (ct not in _CH and ct != 3):
        raise ValueError(f"unsupported PNG (depth {depth}, colour type {ct}, interlace {il})")
    c = 1 if ct == 3 else _CH[ct]
    stride = w * c
    raw = np.frombuffer(zlib.decompress(b"".join(idat)), np.uint8).reshape(h, stride + 1)
    out = np.zeros((h, stride), np.uint8)
    prev = np.zeros(stride, np.int32)
    for y in range(h):
        f, row = raw[y, 0], raw[y, 1:].astype(np.int32)
        if f == 0:
            cur = row
        elif f == 2:
            cur = (row + prev) & 255
        elif f == 1:
            cur = np.empty_like(row)
            for k in range(c):          # running sum per channel
                cur[k::c] = np.cumsum(row[k::c]) & 255
        else:
            cur = row.copy()
            r, p = cur.tolist(), prev.tolist()
            for x in range(stride):
                a = r[x - c] if x >= c else 0
                b = p[x]
                if f == 3:
                    r[x] = (r[x] + ((a + b) >> 1)) & 255
                else:
                    cc = p[x - c] if x >= c else 0
                    pa, pb, pc = abs(b - cc), abs(a - cc), abs(a + b - 2 * cc)
                    pred = a if pa <= pb and pa <= pc else (b if pb <= pc else cc)
                    r[x] = (r[x] + pred) & 255
            cur = np.array(r, np.int32)
        out[y] = cur
        prev = cur
    img = out.reshape(h, w, c)
    if ct == 3:
        img = plte[img[:, :, 0]]
    return img


def to_gray(img):
    if img.shape[2] == 1:
        return img[:, :, 0]
    if img.shape[2] == 2:
        return img[:, :, 0]
    return (img[:, :, :3].astype(np.uint16).sum(2) // 3).astype(np.uint8)


def resize_nearest(a, w, h):
    if a.shape[1] == w and a.shape[0] == h:
        return a
    ys = (np.arange(h) * a.shape[0] / h).astype(int)
    xs = (np.arange(w) * a.shape[1] / w).astype(int)
    return a[ys][:, xs]


def median3(img):
    """3x3 median per channel (uint8 h, w, c)."""
    h, w = img.shape[:2]
    p = np.pad(img, ((1, 1), (1, 1), (0, 0)), mode="edge")
    st = np.stack([p[dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3)])
    st.sort(axis=0)
    return st[4]
