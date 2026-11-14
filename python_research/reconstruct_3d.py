"""The Met objects held in one hand, turning in the hand like the Muzeul Olteniei objects photographed on
their turntable - from one or two museum photographs each.

A 3D reconstruction gives only the object's SHAPE; every pixel shown is the museum's photograph:
  shape    TripoSR (third_party/TripoSR, Tochilkin et al. 2024) reconstructs the object from its main
           cut-out; each of N_VIEWS views of a turn is ray-marched to an opacity and a DEPTH map (the
           expected distance at which the ray stops), not kept as a picture: TripoSR's own colours are
           those of a 512 px input seen through a coarse volume, blurred, and its far side is invented
  colour   every pixel of a view is the surface point its depth gives, projected into the camera of a
           real photograph and read there, if that camera sees the point (its own depth map agrees): the
           FRONT photograph (the main cut-out, the turn's view 0), else the BACK one - the Met's
           photograph of the other side where it has one (BACK), otherwise the front mirrored across the
           turning axis (weapons, vessels and helmets are close to mirror-symmetric); only where neither
           sees the point (a strip seen edge-on) does TripoSR's own colour remain
  turn     about the object's own axis, found as in the first version (best_tilt: the model stands an
           object photographed from a little above tilted; the axis is the one about which its silhouette
           leans least), starting exactly at the photograph's camera - view 0 IS the photograph, and the
           quality falls off smoothly with the angle; an object lying lengthwise (the pistol, the
           gauntlet) rolls about its length, since its length must stay the same in the hand

The views are cleared of the model's faint haze, cropped, brought to the main cut-out's height (lying
objects: its length; at most VIEW_PX) and saved as data/objects/views/<object>/NN.png; in the hand the
object turns from its photograph all the way round and back (data/objects/turn_views.json, read by
load_catalog()). The depth and opacity maps are kept in data/objects/ai_renders/<object>/turn.npz, so
only --force reconstructs again. --sheet saves data/objects/turn_views_preview.jpg (every second view).
Two weapons are too thin for TripoSR (SHAFTS): their shape is made from the photograph's outline (relief).

Usage: python reconstruct_3d.py [--force] [--sheet] [--only name,name]"""
import argparse
import json
import math
import re
import sys
import types

import cv2
import numpy as np

from common.handheld import CATALOG_DIR, _bleed, catalog_entries, sprite_path
from common.imaging import read_image, write_image
from common.paths import IMAGES_DIR, ROOT
from met_views import BACK, fetch, on_canvas, straight

sys.path.insert(0, str(ROOT / "third_party" / "TripoSR"))
for unused in ("torchmcubes", "rembg", "trimesh"):  # mesh extraction, background removal, mesh export: not used
    sys.modules.setdefault(unused, types.SimpleNamespace(marching_cubes=None))

RENDERS = CATALOG_DIR / "ai_renders"
VIEWS_DIR = CATALOG_DIR / "views"
OUT = CATALOG_DIR / "turn_views.json"
N_VIEWS, SIZE, UP = 24, 512, 2  # views of one turn (15 degrees apart), ray-marched size, enlargement of the maps
VIEW_PX = 900                   # the tallest view, pixels
DISTANCE, FOV_DEG = 1.9, 40.0   # TripoSR's camera
SEEN = 0.035                    # a source camera sees a point if its depth map agrees within this (scene units)
OBJECTS = ["hippopotamus_william", "amphora_small_geometric", "amphora_small_cypriot", "amphora_small_etruscan",
           "aquamanile_lion", "helmet_burgonet", "gauntlet_mitten", "pistol_flintlock", "spearhead_bronze",
           "javelin_japanese", "dagger_mughal", "war_hammer"]
# after the review sheets:
MIRRORED = {"helmet_burgonet"}  # photographed in profile and mirror-symmetric, but reconstructed hollow where it
                                # faces: it turns half-way and back, by its skull, never showing that side; its
                                # views past the quarter turn are those before it, mirrored (textured, views)
SHAFTS = {"javelin_japanese", "war_hammer"}  # too thin for TripoSR (the shaft vanished, a loose flap appeared):
                                             # their shape is made from the photograph's outline instead (relief)


def load_model():
    """TSR.from_pretrained, with the checkpoint's ViT keys renamed as the installed transformers names them."""
    import torch
    from huggingface_hub import hf_hub_download
    from omegaconf import OmegaConf
    from tsr.models import nerf_renderer
    from tsr.system import TSR

    nerf_renderer.TriplaneNeRFRenderer._forward = _forward_maps
    cfg = OmegaConf.load(hf_hub_download("stabilityai/TripoSR", "config.yaml"))
    OmegaConf.resolve(cfg)
    model = TSR(cfg)
    ckpt = torch.load(hf_hub_download("stabilityai/TripoSR", "model.ckpt"), map_location="cpu")
    names = {"attention.attention.query": "attention.q_proj", "attention.attention.key": "attention.k_proj",
             "attention.attention.value": "attention.v_proj", "attention.output.dense": "attention.o_proj",
             "intermediate.dense": "mlp.fc1", "output.dense": "mlp.fc2"}
    renamed = {}
    for k, v in ckpt.items():
        m = re.match(r"(image_tokenizer\.model\.)encoder\.layer\.(\d+)\.(.+)", k)
        if m:
            rest = m.group(3)
            for a, b in names.items():
                if rest.startswith(a):
                    rest = b + rest[len(a):]
                    break
            k = f"{m.group(1)}layers.{m.group(2)}.{rest}"
        renamed[k] = v
    model.load_state_dict(renamed)
    model.renderer.set_chunk_size(8192)
    return model.to("cuda")


def _forward_maps(self, decoder, triplane, rays_o, rays_d, **kwargs):
    """TriplaneNeRFRenderer._forward, returning per ray: the colour premultiplied by the opacity, the
    opacity, and the expected distance along the ray premultiplied by the opacity (the original
    composites the colour onto white)."""
    import torch
    from tsr.utils import rays_intersect_bbox

    shape = rays_o.shape[:-1]
    rays_o, rays_d = rays_o.view(-1, 3), rays_d.view(-1, 3)
    t_near, t_far, valid = rays_intersect_bbox(rays_o, rays_d, self.cfg.radius)
    t_near, t_far = t_near[valid], t_far[valid]
    t_vals = torch.linspace(0, 1, self.cfg.num_samples_per_ray + 1, device=triplane.device)
    t_mid = (t_vals[:-1] + t_vals[1:]) / 2.0
    z_vals = t_near * (1 - t_mid[None]) + t_far * t_mid[None]
    xyz = rays_o[valid][:, None, :] + z_vals[..., None] * rays_d[valid][..., None, :]
    out = self.query_triplane(decoder=decoder, positions=xyz, triplane=triplane)
    alpha = 1 - torch.exp(-(t_vals[1:] - t_vals[:-1]) * out["density_act"][..., 0])
    acc = torch.cat([torch.ones_like(alpha[:, :1]), torch.cumprod(1 - alpha[:, :-1] + 1e-10, dim=-1)], dim=-1)
    w = alpha * acc
    maps = torch.zeros(rays_o.shape[0], 5, device=triplane.device)
    maps[valid, :3] = (w[..., None] * out["color"]).sum(dim=-2)
    maps[valid, 3] = w.sum(dim=-1)
    maps[valid, 4] = (w * z_vals).sum(dim=-1)
    return maps.view(*shape, 5)


def poses(n: int, tilt_deg: float, lengthwise: bool) -> np.ndarray:
    """n camera-to-world matrices (columns: right, up, back, position) of a turn that starts at TripoSR's
    own camera - the photograph's - and goes about the object's axis: upright objects, the vertical (z)
    turned by tilt_deg towards the camera; objects lying lengthwise, the image's horizontal (y)."""
    start = np.eye(4)
    start[:3, :3] = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)  # right = +y, up = +z, back = +x
    start[:3, 3] = (DISTANCE, 0, 0)
    t = math.radians(tilt_deg)
    axis = np.array([0.0, 1.0, 0.0]) if lengthwise else np.array([math.sin(t), 0.0, math.cos(t)])
    out = []
    for theta in np.arange(n) * 2 * math.pi / n:
        k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        turn = np.eye(4)
        turn[:3, :3] = np.eye(3) + math.sin(theta) * k + (1 - math.cos(theta)) * k @ k  # Rodrigues
        out.append(turn @ start)
    return np.array(out)


def rays(c2w: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Origin (3,) and unit directions (size, size, 3) of a camera's pixels (their centres)."""
    f = 0.5 * size / math.tan(0.5 * math.radians(FOV_DEG))
    i = (np.arange(size) + 0.5 - size / 2) / f
    d = np.stack(np.broadcast_arrays(i[None, :], -i[:, None], -np.ones((size, size))), -1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    return c2w[:3, 3], d @ c2w[:3, :3].T


def project(points: np.ndarray, c2w: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """World points -> a camera's pixel coordinates (as cv2.remap wants them) and their distance to it."""
    f = 0.5 * size / math.tan(0.5 * math.radians(FOV_DEG))
    rel = points - c2w[:3, 3]
    cam = rel @ c2w[:3, :3]
    z = np.maximum(-cam[..., 2], 1e-6)
    return (size / 2 + f * cam[..., 0] / z - 0.5).astype(np.float32), (size / 2 - f * cam[..., 1] / z - 0.5).astype(np.float32), \
        np.linalg.norm(rel, axis=-1)


def render(model, code, c2ws: np.ndarray, size: int) -> np.ndarray:
    """(views, size, size, 5) float maps: premultiplied RGB, opacity, premultiplied distance."""
    import torch

    out = []
    with torch.no_grad():
        for c2w in c2ws:
            o, d = rays(c2w, size)
            o = torch.from_numpy(np.broadcast_to(o, d.shape).copy()).float().cuda()
            out.append(model.renderer(model.decoder, code, o, torch.from_numpy(d).float().cuda()).cpu().numpy())
    return np.array(out)


def lean(alpha: np.ndarray) -> float:
    """How far a silhouette leans: its top fifth's centre minus its bottom fifth's, in heights."""
    ys = np.nonzero(alpha.max(1) > 0.5)[0]
    if len(ys) < 10:
        return 0.0
    y1, y2 = ys.min(), ys.max()
    h, cols = y2 - y1 + 1, np.arange(alpha.shape[1])

    def centre(lo: int, hi: int) -> float:
        w = alpha[lo:hi].sum(0)
        return float((w * cols).sum() / max(w.sum(), 1e-6))
    return (centre(y1, y1 + h // 5 + 1) - centre(y2 - h // 5, y2 + 1)) / h


def best_tilt(model, code) -> float:
    """The axis' tilt (-30..30 degrees) at which the silhouette leans least over a turn of 12 views."""
    scores = {}
    for tilt in np.arange(-30, 31, 2.0):
        maps = render(model, code, poses(12, float(tilt), False), 96)
        scores[float(tilt)] = float(np.sqrt(np.mean([lean(m[..., 3]) ** 2 for m in maps])))
    return min(scores, key=scores.get)


def upright(entry: dict) -> np.ndarray:
    """The main cut-out as photographed (the catalog's rotation undone): what TripoSR is given."""
    sprite = cv2.imread(str(sprite_path(entry)), cv2.IMREAD_UNCHANGED)
    rot = entry.get("rotate", 0)
    return np.ascontiguousarray(np.rot90(sprite, -rot // 90)) if rot else sprite


def reconstruct(model, name: str, entry: dict) -> None:
    """Ray-marches the object's turn into RENDERS/<name>/turn.npz (maps, poses, tilt)."""
    import torch
    from PIL import Image
    from tsr.utils import resize_foreground

    sprite = upright(entry)
    image = np.asarray(resize_foreground(Image.fromarray(cv2.cvtColor(sprite, cv2.COLOR_BGRA2RGBA)), 0.85)).astype(np.float32) / 255
    rgb = image[..., :3] * image[..., 3:] + 0.5 * (1 - image[..., 3:])  # on grey, as TripoSR was trained
    with torch.no_grad():
        code = model([Image.fromarray((rgb * 255).astype(np.uint8))], device="cuda")[0]
    lengthwise = "width_m" in entry
    tilt = 0.0 if lengthwise else best_tilt(model, code)
    c2ws = poses(N_VIEWS, tilt, lengthwise)
    maps = render(model, code, c2ws, SIZE)
    (RENDERS / name).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RENDERS / name / "turn.npz", maps=maps.astype(np.float16), poses=c2ws, tilt=tilt)
    print(f"{name}: tilt {tilt:+.0f} degrees", flush=True)


def enlarged(maps: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A view's maps at size: straight BGR colour (0-255), opacity (0-1), distance."""
    m = cv2.resize(maps.astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)
    alpha = np.clip(m[..., 3], 0, 1)
    safe = np.maximum(alpha, 1e-3)[..., None]
    return np.clip(m[..., 2::-1] / safe, 0, 1) * 255, alpha, m[..., 4] / safe[..., 0]


def box(alpha: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(alpha > 0.5)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def fitted(photo: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """A cut-out (BGRA, tight) placed where a view's silhouette is: stretched to its bounding box."""
    x1, y1, x2, y2 = box(alpha)
    out = np.zeros(alpha.shape + (4,), np.float32)
    out[y1:y2, x1:x2] = cv2.resize(photo.astype(np.float32), (x2 - x1, y2 - y1), interpolation=cv2.INTER_AREA)
    return out


def overlap(photo: np.ndarray, alpha: np.ndarray) -> float:
    a, b = fitted(photo, alpha)[..., 3] > 127, alpha > 0.5
    return float((a & b).sum() / max(1, (a | b).sum()))


def back_photo(name: str, entry: dict, front: np.ndarray, alpha_back: np.ndarray, lengthwise: bool) -> tuple[np.ndarray, str]:
    """What the camera opposite the photograph's sees: the Met's photo of the other side, turned the way
    that fits the reconstruction's silhouette from there best, if it fits well; else the front mirrored
    across the turning axis."""
    mirrored = np.ascontiguousarray(front[::-1] if lengthwise else front[:, ::-1])
    cut = RENDERS / name / "back.png"
    if not cut.exists() or name in MIRRORED:
        return mirrored, "front mirrored"
    real = cv2.imread(str(cut), cv2.IMREAD_UNCHANGED)
    ways = {"as photographed": real, "mirrored": real[:, ::-1], "upside down": real[::-1], "turned 180": real[::-1, ::-1]}
    expected = "turned 180" if lengthwise else "as photographed"
    scores = {k: overlap(np.ascontiguousarray(v), alpha_back) for k, v in ways.items()}
    best = max(scores, key=scores.get)
    way = best if scores[best] > scores[expected] + 0.03 else expected
    if scores[way] < 0.8 or scores[way] < overlap(mirrored, alpha_back) - 0.05:
        return mirrored, f"front mirrored (the Met's other side fits only {scores[way]:.2f})"
    return np.ascontiguousarray(ways[way]), f"the Met's other side, {way} ({scores[way]:.2f})"


def clean(alpha: np.ndarray) -> np.ndarray:
    """A view's opacity without the reconstruction's haze: only what is within a few pixels of its solid
    body (parts over half opaque, at least 5% of the largest), with a firm edge."""
    solid = (alpha > 0.5).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
    if n > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep = np.isin(labels, 1 + np.nonzero(areas >= 0.05 * areas.max())[0])
        near = cv2.dilate(keep.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        alpha = np.where(near, alpha, 0)
    return np.clip((alpha - 0.25) / 0.5, 0, 1)


def textured(name: str, entry: dict) -> tuple[list[np.ndarray], str]:
    """The turn's views 1..N-1 as straight uint8 BGRA (the catalog's orientation), coloured from the photos."""
    data = np.load(RENDERS / name / "turn.npz")
    maps, c2ws = data["maps"].astype(np.float32), data["poses"]
    size, lengthwise, half = SIZE * UP, "width_m" in entry, N_VIEWS // 2
    front = upright(entry)
    sources = []
    for k, photo, note in ((0, front, None), (half, None, None)):
        _, alpha, depth = enlarged(maps[k], size)
        if photo is None:
            photo, note = back_photo(name, entry, front, alpha, lengthwise)
        sources.append((c2ws[k], fitted(photo, alpha), depth, alpha))
    out = []
    for k in range(1, N_VIEWS):
        colour, alpha, depth = enlarged(maps[k], size)
        o, d = rays(c2ws[k], size)
        points = o + depth[..., None] * d
        order = sources if abs(k - half) > N_VIEWS / 4 else sources[::-1]  # the nearer photograph first
        done = np.zeros(alpha.shape, bool)
        for c2w, photo, source_depth, source_alpha in order:
            u, v, dist = project(points, c2w, size)
            there = cv2.remap(source_depth, u, v, cv2.INTER_LINEAR, borderValue=1e6)
            solid = cv2.remap(source_alpha, u, v, cv2.INTER_LINEAR, borderValue=0)
            pixel = cv2.remap(photo, u, v, cv2.INTER_LINEAR, borderValue=0)
            seen = (np.abs(there - dist) < SEEN) & (solid > 0.5) & (pixel[..., 3] > 200) & ~done
            colour[seen] = pixel[seen][:, :3]
            done |= seen
        view = np.dstack([colour, clean(alpha) * 255])
        out.append(np.clip(np.rint(view), 0, 255).astype(np.uint8))
    if name in MIRRORED:  # a mirror-symmetric object seen from 180 - a degrees is its view from a degrees, mirrored
        first = np.clip(np.rint(sources[0][1]), 0, 255).astype(np.uint8)  # view 0: the photograph where the turn starts
        seen_from = [first] + out
        for k in range(N_VIEWS // 4 + 1, 3 * N_VIEWS // 4):
            out[k - 1] = np.ascontiguousarray(seen_from[(half - k) % N_VIEWS][:, ::-1])
        note = "the front's views mirrored"
    rot = entry.get("rotate", 0)
    return [np.ascontiguousarray(np.rot90(v, rot // 90)) if rot else v for v in out], note


def relief(front: np.ndarray) -> list[np.ndarray]:
    """The turn's views 1..N-1 of a thin, upright object from its outline alone: every row of the cut-out
    is a solid whose cross-section is an ellipse per stretch of the outline - as wide as the stretch, as
    thick as the shaft (the median stretch) at most - turning about the shaft's axis. Its near half shows
    the front photograph, its far half the same photograph seen through (the front mirrored)."""
    scale = min(1.0, VIEW_PX / front.shape[0])
    size = (max(1, round(front.shape[1] * scale)), max(1, round(front.shape[0] * scale)))
    front = cv2.resize(front, size, interpolation=cv2.INTER_AREA)
    back = front[:, ::-1]
    h, w = front.shape[:2]
    runs = []  # (row, first column, last column)
    for y in range(h):
        solid = np.flatnonzero(front[y, :, 3] > 127)
        if len(solid):
            for part in np.split(solid, np.flatnonzero(np.diff(solid) > 1) + 1):
                runs.append((y, part[0], part[-1]))
    widths = np.array([b - a + 1 for _, a, b in runs], float)
    shaft = float(np.median(widths)) / 2  # the shaft's radius
    thin = [(a + b) / 2 for (_, a, b), wd in zip(runs, widths) if wd <= 3 * shaft]
    axis = float(np.median(thin))
    reach = int(np.ceil(max(max(axis - a, b - axis) for _, a, b in runs) + shaft)) + 2
    out = []
    for k in range(1, N_VIEWS):
        theta = 2 * math.pi * k / N_VIEWS
        view = np.zeros((h, 2 * reach + 1, 4), np.uint8)
        depth = np.full((h, 2 * reach + 1), -1e9, np.float32)
        for y, a, b in runs:
            c, half = (a + b) / 2, (b - a + 1) / 2
            thick = min(half, shaft)
            n = int(4 * (half + thick)) + 8
            phi = np.linspace(0, 2 * math.pi, n, endpoint=False)
            x, z = c + half * np.cos(phi), thick * np.sin(phi)
            near = z >= 0
            col = np.clip(np.rint(x), a, b).astype(int)
            colour = np.where(near[:, None], front[y, col], back[y, np.clip(w - 1 - col, 0, w - 1)])
            tx = np.rint(reach + (x - axis) * math.cos(theta) + z * math.sin(theta)).astype(int)
            tz = (-(x - axis) * math.sin(theta) + z * math.cos(theta)).astype(np.float32)
            order = np.argsort(tz)  # the nearest written last
            tx, tz, colour = tx[order], tz[order], colour[order]
            ahead = tz > depth[y, tx]
            view[y, tx[ahead]] = colour[ahead]
            depth[y, tx[ahead]] = tz[ahead]
        view[..., 3] = np.where(view[..., 3] > 127, 255, 0)
        gaps = (view[..., 3] == 0) & (np.roll(view[..., 3], 1, 1) > 0) & (np.roll(view[..., 3], -1, 1) > 0)
        view[gaps] = np.roll(view, 1, 1)[gaps]  # a column the samples skipped
        view[..., 3] = cv2.GaussianBlur(view[..., 3], (3, 3), 0)
        out.append(view)
    return out


def premultiplied_view(view: np.ndarray) -> np.ndarray:
    v = view.astype(np.float32)
    v[..., :3] *= v[..., 3:] / 255
    return v


def views(name: str, entry: dict) -> list[str]:
    """The object's turning steps (data/objects/views/<name>/): its photograph, the turn, the photograph."""
    main = cv2.imread(str(sprite_path(entry)), cv2.IMREAD_UNCHANGED)
    if name in SHAFTS:
        turn, note = relief(upright(entry)), "front mirrored"
        rot = entry.get("rotate", 0)
        turn = [np.ascontiguousarray(np.rot90(v, rot // 90)) for v in turn] if rot else turn
    else:
        turn, note = textured(name, entry)
    canvases = [straight(c) for c in on_canvas([main] + [straight(premultiplied_view(v)) for v in turn], "width_m" in entry, VIEW_PX)[0]]
    folder = VIEWS_DIR / name
    folder.mkdir(parents=True, exist_ok=True)
    for old in list(folder.glob("*.png")) + list(folder.glob("*.json")):
        old.unlink()
    if name in MIRRORED:
        canvases = canvases[:N_VIEWS // 2 + 1]  # half a turn; the demo plays the list forth and back
    for k, c in enumerate(canvases[1:], 1):
        cv2.imwrite(str(folder / f"{k:02d}.png"), _bleed(c), [cv2.IMWRITE_PNG_COMPRESSION, 9])
    print(f"{name}: {len(canvases) - 1} views, back: {note}", flush=True)
    steps = [name] + [f"views/{name}/{k:02d}" for k in range(1, len(canvases))]
    return steps if name in MIRRORED else steps + [name]  # all the way round, back at the photograph


def cut_backs(names: list[str], entries: dict) -> None:
    """The Met's photos of the other side (met_views.BACK), cut out like the main ones: RENDERS/<name>/back.png."""
    from build_catalog import cut_out
    from common.segmentation import load_yolo

    yolo = None
    for name in names:
        out = RENDERS / name / "back.png"
        if name not in BACK or out.exists():
            continue
        yolo = yolo or load_yolo("m")
        entry = entries[name]
        photo = read_image(fetch(name, *BACK[name], read_image(IMAGES_DIR / entry["photo"])))
        write_image(out, cut_out(yolo, photo, entry.get("class", "vase"), entry.get("box"), 0))


def sheet(names: list[str], entries: dict) -> np.ndarray:
    rows = []
    for name in names:
        files = [sprite_path(entries[name])] + sorted((VIEWS_DIR / name).glob("*.png"))[1::2]
        tiles = []
        for f in files:
            v = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
            a = v[..., 3:] / 255.0
            t = (a * v[..., :3] + (1 - a) * 200).astype(np.uint8)
            s = min(200 / t.shape[0], 260 / t.shape[1])
            t = cv2.resize(t, (max(1, round(t.shape[1] * s)), max(1, round(t.shape[0] * s))), interpolation=cv2.INTER_AREA)
            tile = np.full((200, 264, 3), 200, np.uint8)
            tile[200 - t.shape[0]:, (264 - t.shape[1]) // 2:(264 - t.shape[1]) // 2 + t.shape[1]] = t
            tiles.append(tile)
        rows.append(np.pad(np.hstack(tiles), ((0, 4), (0, 0), (0, 0)), constant_values=255))
    width = max(r.shape[1] for r in rows)
    return np.vstack([np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0)), constant_values=255) for r in rows])


def main() -> None:
    parser = argparse.ArgumentParser(description="Turn the one-hand Met objects: TripoSR's shape, the photographs' pixels")
    parser.add_argument("--force", action="store_true", help="Reconstruct again")
    parser.add_argument("--sheet", action="store_true", help="Also save turn_views_preview.jpg")
    parser.add_argument("--only", help="Comma-separated objects")
    args = parser.parse_args()
    entries = {sprite_path(e).stem: e for e in catalog_entries()}
    names = args.only.split(",") if args.only else OBJECTS
    cut_backs(names, entries)
    todo = [n for n in names if n not in SHAFTS and (args.force or not (RENDERS / n / "turn.npz").exists())]
    if todo:
        model = load_model()
        for name in todo:
            reconstruct(model, name, entries[name])
    result = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    for name in names:
        result[name] = views(name, entries[name])
    OUT.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"Saved: {OUT} ({len(result)} objects)")
    if args.sheet:
        print("Saved:", write_image(CATALOG_DIR / "turn_views_preview.jpg", sheet([n for n in names if n in result], entries)))


if __name__ == "__main__":
    main()
