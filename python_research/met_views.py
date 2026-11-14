"""The Met's photographs of the other side of the objects held in one hand. The Met photographed many of
its objects from several sides (the "additional images" of its Open Access records); reconstruct_3d.py
colours the far side of a turning object from the photograph of that side (BACK), where there is one.

Saves photos_module2/open_access/views/<object>_<k>.jpg (the record's photo k, at most as large as the
object's main photo). Also holds the helpers that bring an object's views to one size (on_canvas, straight).

Usage: python met_views.py"""
import json
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from common.handheld import catalog_entries, sprite_path
from common.imaging import read_image, write_image
from common.paths import IMAGES_DIR

API = "https://collectionapi.metmuseum.org/public/collection/v1/objects/"
PHOTOS = IMAGES_DIR / "views"
VIEW_PX = 1200  # the tallest view, pixels, unless on_canvas is told otherwise
# object -> (its Met record, the record's photo that shows its other side)
BACK = {
    "amphora_small_geometric": (251269, 3),
    "amphora_small_etruscan": (251468, 1),
    "hippopotamus_william": (544227, 3),
    "pistol_flintlock": (33322, 1),
    "gauntlet_mitten": (22771, 3),
}


def fetch(name: str, oid: int, k: int, main: np.ndarray) -> Path:
    """The record's photo k, at most as large as the main photo (CREDITS.md rule)."""
    path = PHOTOS / f"{name}_{k}.jpg"
    if path.exists():
        return path
    req = lambda url: urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "dissertation-research"}),
                                             timeout=120).read()
    record = json.loads(req(API + str(oid)))
    url = ([record["primaryImage"]] + record.get("additionalImages", []))[k]
    image = cv2.imdecode(np.frombuffer(req(url), np.uint8), cv2.IMREAD_COLOR)
    scale = max(main.shape[:2]) / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(image, (round(image.shape[1] * scale), round(image.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    write_image(path, image)
    time.sleep(0.2)
    return path


def premultiplied(sprite: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Float premultiplied BGRA at size (w, h)."""
    pm = sprite.astype(np.float32)
    pm[..., :3] *= pm[..., 3:] / 255
    return cv2.resize(pm, size, interpolation=cv2.INTER_AREA if size[1] < sprite.shape[0] else cv2.INTER_LINEAR)


def on_canvas(views: list[np.ndarray], lengthwise: bool, view_px: int = VIEW_PX) -> tuple[list[np.ndarray], tuple[int, int]]:
    """The views at one size (the first's height, or its width for an object lying lengthwise, at most
    view_px) on one canvas as wide and tall as the largest: premultiplied float BGRA."""
    first = views[0]
    if lengthwise:  # the same length
        length = min(first.shape[1], round(view_px * first.shape[1] / max(first.shape[:2])))
        sizes = [(length, max(1, round(v.shape[0] * length / v.shape[1]))) for v in views]
    else:  # the same height
        height = min(first.shape[0], view_px)
        sizes = [(max(1, round(v.shape[1] * height / v.shape[0])), height) for v in views]
    w, h = max(s[0] for s in sizes), max(s[1] for s in sizes)
    canvases = []
    for v, (vw, vh) in zip(views, sizes):
        c = np.zeros((h, w, 4), np.float32)
        x, y = (w - vw) // 2, (h - vh) // 2 if lengthwise else h - vh  # centred / standing on the bottom
        c[y:y + vh, x:x + vw] = premultiplied(v, (vw, vh))
        canvases.append(c)
    return canvases, (w, h)


def straight(pm: np.ndarray) -> np.ndarray:
    """Premultiplied float BGRA -> straight uint8 BGRA cropped to the object (one pixel of margin)."""
    alpha = pm[..., 3]
    out = pm.copy()
    out[..., :3] /= np.maximum(alpha[..., None] / 255, 1e-3)
    ys, xs = np.nonzero(alpha > 1)
    out = out[max(0, ys.min() - 1):ys.max() + 2, max(0, xs.min() - 1):xs.max() + 2]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def main() -> None:
    entries = {sprite_path(e).stem: e for e in catalog_entries()}
    for name, (oid, k) in BACK.items():
        print(fetch(name, oid, k, read_image(IMAGES_DIR / entries[name]["photo"])))


if __name__ == "__main__":
    main()
