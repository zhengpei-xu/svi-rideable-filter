"""Equirectangular panorama -> perspective (pinhole) views.

A view is defined by yaw (deg, 0 = horizontal centre of the panorama image,
positive to the right), pitch (deg, positive up), horizontal FOV and output
size. Baidu panoramas are vehicle-aligned, so yaw is relative to the image,
not to north; use the Baidu NorthDir/MoveDir metadata to convert if needed.

The default set, 4 views of 90 deg at pitch 0, tiles the full horizon and
stays inside the valid band (pitch -45..+45) of the leaf-on pack (a 90 deg
square view at pitch 0 reaches at most 45 deg latitude), so leaf-on and full
panoramas give the same kind of views and one head serves both packs. The same
function makes the side views the safety work uses (e.g. FOV 90, pitch -5,
16:9).
"""
from __future__ import annotations

import io
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image

DEFAULT_VIEWS = ((0, 0), (90, 0), (180, 0), (270, 0))  # (yaw, pitch)


@lru_cache(maxsize=64)
def _maps(src_w, src_h, yaw, pitch, fov, out_w, out_h):
    f = 0.5 * out_w / np.tan(np.radians(fov) / 2)
    x = np.arange(out_w) - (out_w - 1) / 2
    y = np.arange(out_h) - (out_h - 1) / 2
    xx, yy = np.meshgrid(x, y)
    # camera frame: x right, y down, z forward
    d = np.stack([xx, yy, np.full_like(xx, f)], -1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    p, t = np.radians(pitch), np.radians(yaw)
    rx = np.array([[1, 0, 0], [0, np.cos(p), np.sin(p)], [0, -np.sin(p), np.cos(p)]])
    ry = np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])
    d = d @ (ry @ rx).T
    lon = np.arctan2(d[..., 0], d[..., 2])           # -pi..pi, 0 = image centre
    lat = np.arcsin(np.clip(-d[..., 1], -1, 1))      # +up
    mx = ((lon / (2 * np.pi) + 0.5) * src_w) % src_w
    my = (0.5 - lat / np.pi) * src_h
    return mx.astype(np.float32), np.clip(my, 0, src_h - 1).astype(np.float32)


def decode(data: bytes, max_w: int = 2048) -> np.ndarray:
    img = Image.open(io.BytesIO(data))
    img.draft("RGB", (max_w, max_w // 2))  # fast JPEG downscale
    img = img.convert("RGB")
    if img.width > max_w:
        img = img.resize((max_w, max_w // 2), Image.BILINEAR)
    return np.asarray(img)


def perspective(pano: np.ndarray, yaw=0.0, pitch=0.0, fov=90.0, size=(224, 224)) -> np.ndarray:
    h, w = pano.shape[:2]
    mx, my = _maps(w, h, float(yaw), float(pitch), float(fov), size[0], size[1])
    return cv2.remap(pano, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def views(data: bytes, spec=DEFAULT_VIEWS, fov=90.0, size=(224, 224)) -> list[np.ndarray]:
    pano = decode(data)
    return [perspective(pano, y, p, fov, size) for y, p in spec]
