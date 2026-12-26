"""Parametric visible meshes in millimetres. Static inspection scenes."""

from dataclasses import dataclass
from math import cos, pi, sin

import cv2
import numpy as np

from .lighting import LIGHT_XY
from .table import TILE

KINDS = ("硬币", "螺母", "螺钉")
SURFACES = ("陶瓷白", "拉丝钢", "白橡木", "炭黑橡胶")
LIGHTS = ("强光", "常光", "弱光")
COLORS = [
    (0.85, 0.57, 0.18),
    (0.67, 0.72, 0.77),
    (0.73, 0.35, 0.19),
    (0.25, 0.29, 0.34),
    (0.48, 0.53, 0.59),
    (0.74, 0.64, 0.39),
]


def fmt(a):
    return " ".join(f"{v:.7g}" for v in a)


def lathe(name, rings, n=36, hollow=False):
    # Each ring is (radius, height, optional polygon side count).
    verts = []
    faces = []
    for r, z, *poly in rings:
        for i in range(n):
            a = 2 * pi * i / n
            q = pi / poly[0] if poly else 0
            d = r * cos(q) / cos(a % (2 * q) - q) if poly else r
            verts.append((d * cos(a), d * sin(a), z))
    for j in range(len(rings) if hollow else len(rings) - 1):
        for i in range(n):
            a = j * n + i
            b = j * n + (i + 1) % n
            c = (a + n) % len(verts)
            d = (b + n) % len(verts)
            faces.extend([(a, b, d), (a, d, c)])
    if not hollow:
        k = len(verts) - n
        for i in range(1, n - 1):
            faces.extend([(0, i + 1, i), (k, k + i, k + i + 1)])
    return f'<mesh name="{name}" scale=".001 .001 .001" smoothnormal="false" vertex="{fmt(np.ravel(verts))}" face="{fmt(np.ravel(faces))}"/>'


def meshes():
    out = []
    for j in range(3):
        r = 10 + j * 2
        out.append(
            lathe(
                f"coin{j}",
                [
                    (r - 0.45, 0),
                    (r, 0.35),
                    (r, 1.85),
                    (r - 0.4, 2.2),
                    (r - 1, 2.2),
                    (r - 1.3, 1.9),
                    (r - 2, 1.9),
                    (r - 2.25, 2.05),
                    (r - 2.5, 1.9),
                ],
                60,
            )
        )
        r = 8 + j * 1.6
        h = 6 + j * 1.2
        p = 6
        out.append(
            lathe(
                f"nut{j}",
                [
                    (r * 0.85, 0, p),
                    (r, 0.95, p),
                    (r, h - 1, p),
                    (r * 0.85, h, p),
                    (r * 0.52, h),
                    (r * 0.43, h - 0.7),
                    (r * 0.43, 0.7),
                    (r * 0.52, 0),
                ],
                48,
                True,
            )
        )
        for style, sides, height, hole in (
            ("square", 4, 6, 0.35),
            ("thin", 6, 3, 0.54),
            ("flange", 6, 8, 0.40),
        ):
            rings = [
                (r, 0, sides),
                (r, height - 0.6, sides),
                (r * 0.9, height, sides),
                (r * hole, height),
                (r * hole, 0),
            ]
            if style == "flange":
                rings[:1] = [(r * 1.18, 0), (r * 1.18, 1.5), (r, 1.5, 6)]
            out.append(lathe(f"{style}{j}", rings, 48, True))
        r = 10 + 2 * j
        out.append(
            lathe(
                f"rim{j}",
                [(r - 0.4, 2.21), (r - 0.4, 2.32), (r - 2, 2.32), (r - 2, 2.21)],
                60,
                True,
            )
        )
        length = 22 + 8 * j
        z = length / 2
        for style in ("round", "flat", "tap", "hex", "socket", "slot", "cross"):
            rings = [(0.25, -z)]
            for k in range(0, length - 4, 2):
                radius = min(2.3, 0.45 + k * 0.45) if style == "tap" else 2.3
                rings.extend([(radius, k + 1 - z), (radius + 0.8, k + 1.7 - z)])
            rings.append((2.5, z))
            if style == "flat":
                rings += [(6, z + 3), (6, z + 4)]
            elif style in ("round", "tap"):
                rings += [(6, z + 0.2), (5.6, z + 2), (4, z + 3.5), (2, z + 4)]
            elif style == "hex":
                rings += [(6, z + 0.1, 6), (6, z + 4, 6)]
            elif style == "socket":
                rings += [(6, z + 0.1), (6, z + 4), (3, z + 4, 6), (3, z + 2, 6)]
            else:
                rings += [(6, z + 0.1), (6, z + 4)]
            out.append(lathe(f"{style}{j}", rings, 24))
    return "".join(out)


@dataclass
class Part:
    kind: int
    x: float
    y: float
    radius: float
    angle: float
    variant: int
    style: str
    pose: float
    base: float
    finish: int


STYLES = (
    ("coin", "rim", "reverse"),
    ("nut", "square", "thin", "flange"),
    ("round", "flat", "tap", "hex", "socket", "slot", "cross"),
)
# Keep stepped flange bases out of the two non-stacking layouts.
FLAT_STYLES = (STYLES[0], tuple(s for s in STYLES[1] if s != "flange"), STYLES[2])
# Two half-gaps at the tile borders also separate objects across adjacent tiles.
CLEARANCE = 0.024
PAIRS = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))


def dimensions(kind, v, style):
    if kind == 0:
        return 10 + 2 * v, 2.4
    if kind == 1:
        return (8 + 1.6 * v) * (1.18 if style == "flange" else 1), {
            "thin": 3,
            "flange": 8,
            "square": 6,
        }.get(style, 6 + 1.2 * v)
    return 15 + 4 * v, 12


def layout(seed, per_tile, complexity=1):
    if complexity not in (0, 1, 2):
        raise ValueError("complexity 必须是 0、1 或 2")
    rng = np.random.default_rng(seed)
    parts = []
    for row in range(3):
        for col in range(4):
            # Retry a crowded tile without reducing the separation requirement.
            for _ in range(5):
                tile = _layout_tile(rng, row, col, per_tile, complexity)
                if tile is not None:
                    parts.extend(tile)
                    break
            else:
                raise ValueError("区域过密，请减小 per_tile")
    return parts


def _layout_tile(rng, row, col, per_tile, complexity):
    parts = []
    occupied = []
    i = 0
    while i < per_tile:
        pair = complexity > 0 and i % 6 == 0 and i + 1 < per_tile
        kinds = PAIRS[(i // 6) % 6] if pair else [int(rng.integers(3))]
        # Reserve a disk around the entire group to isolate intended contacts.
        if complexity == 2:
            guard = 0.030 if pair else (0.025 if kinds[0] == 2 else 0.015)
        else:
            # One extra mm on screws accounts for the width of the head.
            variants = rng.integers(3, size=len(kinds))
            guard = (
                max(
                    (10 + 2 * v, 8 + 1.6 * v, 16 + 4 * v)[kind]
                    for kind, v in zip(kinds, variants)
                )
                * 0.001
                * len(kinds)
            )
            guard += CLEARANCE / 2
        for _ in range(2000):
            xy = rng.uniform(-TILE / 2 + guard, TILE / 2 - guard, 2)
            if all(
                (xy[0] - x) ** 2 + (xy[1] - y) ** 2 > (guard + r + 0.001) ** 2
                for x, y, r in occupied
            ):
                break
        else:
            return None
        occupied.append((*xy, guard))
        xy += [(col - 1.5) * TILE, (1 - row) * TILE]
        a = rng.uniform(-pi, pi)
        finish = int(rng.integers(6))
        base = 0
        for n, kind in enumerate(kinds):
            v = int(variants[n] if complexity < 2 else rng.integers(3))
            style = str(rng.choice((STYLES if complexity == 2 else FLAT_STYLES)[kind]))
            r, h = dimensions(kind, v, style)
            angle = a + n * pi
            pose = pi / 2 if kind == 2 else 0
            pos = xy.copy()
            if pair:
                if complexity == 1:
                    # Point the narrow screw tip towards the partner, keeping the
                    # wider, taller head away from the contact point.
                    contact = r - 4 if kind == 2 else r
                    pos -= contact * 0.001 * np.array([cos(angle), sin(angle)])
                    if kind == 2:
                        angle += pi
                elif n:
                    pos += rng.uniform(0.002, 0.009) * np.array([cos(a), sin(a)])
                    if kind == 2:
                        angle += pi / 2
            elif complexity == 2:
                pose += float(rng.choice([0, 0, 0, pi / 2, -0.25, pi]))
            parts.append(
                Part(kind, *pos, r * 0.001, angle, v, style, pose, base, finish)
            )
            if complexity == 2:
                base = h * 0.001
            i += 1
    return parts


def texture(col):
    rng = np.random.default_rng(20 + col)
    n = 1024
    y, x = np.mgrid[:n, :n].astype("f")
    noise = rng.normal(size=(n, n)).astype("f")
    if col == 0:
        base = [195, 199, 203]
        f = 2 * noise
    elif col == 1:
        base = [141, 152, 163]
        f = 4 * noise + 6 * rng.normal(size=(n, 1)) + 9 * np.sin(x / 120)
    elif col == 2:
        base = [182, 137, 94]
        t = y + 9 * np.sin(x / 150 + y / 71) + 4 * np.sin(x / 70 + y / 180)
        f = (
            3 * noise
            + 6 * np.sin(t * 0.51)
            + 5 * np.sin(t * 0.18)
            + 8 * np.sin(t * 0.032)
            + 6 * np.sin(t * 1.5)
        )
    else:
        base = [49, 55, 62]
        f = 4 * noise + 4 * np.sin((x + y) * 1.1) * np.sin((x - y) * 1.1)
    rgb = np.clip(np.array(base) + f[:, :, None], 0, 255).astype("uint8")
    return cv2.imencode(".png", rgb[:, :, ::-1])[1].tobytes()


def build(cfg, seed):
    parts = layout(seed, cfg["per_tile"], cfg.get("complexity", 1))
    files = {}
    assets = meshes()
    world = ""
    for col in range(4):
        base = texture(col)
        for row in range(3):
            name = f"t{col}_{row}"
            files[f"{name}.png"] = base
            assets += f'<texture name="{name}" type="2d" file="{name}.png"/><material name="{name}" texture="{name}" specular=".04" shininess=".25"/>'
            world += f'<geom type="box" pos="{(col - 1.5) * TILE} {TILE - row * TILE} -.01" size="{TILE / 2} {TILE / 2} .01" material="{name}"/>'
    for i, color in enumerate(COLORS):
        spec, shine = [
            (0.65, 0.35),
            (0.95, 0.8),
            (0.5, 0.24),
            (0.16, 0.09),
            (0.08, 0.04),
            (1, 0.95),
        ][i]
        assets += f'<material name="m{i}" rgba="{fmt(color)} 1" specular="{spec}" shininess="{shine}"/>'
    for i, p in enumerate(parts):
        k, v = p.kind, p.variant
        name = ("coin" if k == 0 else p.style) + str(v)
        # All details share the rigid transform and instance ID of the main mesh.
        world += f'<body name="part{i}" pos="{p.x} {p.y} {p.base}" euler="0 {p.pose} {p.angle}">'
        world += f'<geom name="p{i}" type="mesh" mesh="{name}" material="m{p.finish}"/>'
        if k == 0:
            if p.style == "rim":
                world += f'<geom type="mesh" mesh="rim{v}" material="m{(p.finish + 2) % 6}"/>'
            if p.style == "reverse":
                for j in range(8):
                    a = j * pi / 4
                    world += f'<geom type="box" size=".002 .0005 .0002" pos="{0.004 * cos(a)} {0.004 * sin(a)} .00212" euler="0 0 {a}" material="m1"/>'
            else:
                for t in ["bc", "abged", "abcdg"][v]:
                    dx, dy = {
                        "a": (0, 4),
                        "b": (2, 2),
                        "c": (2, -2),
                        "d": (0, -4),
                        "e": (-2, -2),
                        "g": (0, 0),
                    }[t]
                    sx, sy = (0.002, 0.00044) if t in "adg" else (0.00044, 0.002)
                    world += f'<geom type="box" pos="{dx * 0.001} {dy * 0.001} .00213" size="{sx} {sy} .00019" rgba=".33 .27 .19 1"/>'
        if p.style in ("slot", "cross"):
            for j in range(1 + (p.style == "cross")):
                world += f'<geom type="box" size=".004 .00065 .0001" pos="0 0 {(15 + 4 * v) * 0.001}" euler="0 0 {j * pi / 2}" rgba=".08 .08 .08 1"/>'
        world += "</body>"
    # MSAA resolves adjacent segmentation IDs into unrelated instance numbers.
    xml = f'''<mujoco><compiler angle="radian" eulerseq="XYZ"/>
    <visual><global offwidth="{cfg["width"]}" offheight="{cfg["height"]}"/>
    <quality offsamples="0" shadowsize="0"/>
    <map znear=".002" zfar="4" />
    <headlight ambient=".68 .68 .69" diffuse=".18 .18 .18" specular=".12 .12 .12"/></visual>
    <asset>{assets}</asset><worldbody>
    <light type="directional" pos="0 0 2" dir="{fmt(LIGHT_XY)} -1" diffuse=".15 .14 .13" specular=".50 .50 .50" castshadow="false"/>
    <camera name="inspection" fovy="45" pos="0 0 .32"/>{world}</worldbody></mujoco>'''
    return xml, files, parts
