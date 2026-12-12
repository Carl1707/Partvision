"""Parametric visible meshes in millimetres. Static, collision-free world."""

from dataclasses import dataclass
from math import cos, pi, sin

import cv2
import numpy as np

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
        length = 22 + 8 * j
        rings = [(0.45, -length / 2)]
        for k in range(0, length - 4, 2):
            rings.extend(
                [
                    (2.3, k + 2 - length / 2),
                    (3.25, k + 2.7 - length / 2),
                    (2.35, k + 3.35 - length / 2),
                ]
            )
        poly = [6] if j == 1 else []
        rings.extend(
            [
                (2.6, length / 2),
                (5.5, length / 2, *poly),
                (6, length / 2 + 0.5, *poly),
                (6, length / 2 + 3, *poly),
                (4.8, length / 2 + 4, *poly),
            ]
        )
        out.append(lathe(f"screw{j}", rings, 18))
    return "".join(out)


@dataclass
class Part:
    kind: int
    x: float
    y: float
    radius: float
    angle: float
    variant: int


def layout(seed, per_tile):
    rng = np.random.default_rng(seed)
    parts = []
    for row in range(3):
        for col in range(4):
            points = []
            for i in range(per_tile):
                kind = int(rng.integers(3))
                v = int(rng.integers(3))
                # Tangent pairs are intentional, for testing mild contact.
                if i % 24 in (0, 1):
                    kind = 0
                radius = [10 + 2 * v, 8 + 1.6 * v, 15 + 4 * v][kind] * 0.001
                for attempt in range(500):
                    x, y = rng.uniform(-0.374, 0.374, 2)
                    if i % 24 == 1 and attempt < 30:
                        cx, cy, cr = points[-1]
                        theta = rng.uniform(-pi, pi)
                        x = cx + (cr + radius) * cos(theta)
                        y = cy + (cr + radius) * sin(theta)
                        if max(abs(x), abs(y)) > 0.374:
                            continue
                        if all(
                            (x - a) ** 2 + (y - b) ** 2 > (radius + r + 0.001) ** 2
                            for a, b, r in points[:-1]
                        ):
                            break
                        continue
                    if all(
                        (x - a) ** 2 + (y - b) ** 2 > (radius + r + 0.001) ** 2
                        for a, b, r in points
                    ):
                        break
                else:
                    raise ValueError("区域过密，请减小 per_tile")
                points.append((x, y, radius))
                parts.append(
                    Part(
                        kind,
                        x + (col - 1.5) * 0.8,
                        y + (0.8 - row * 0.8),
                        radius,
                        rng.uniform(-pi, pi),
                        v,
                    )
                )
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
    parts = layout(seed, cfg["per_tile"])
    files = {f"t{i}.png": texture(i) for i in range(4)}
    assets = meshes()
    world = ""
    for col in range(4):
        assets += f'<texture name="t{col}" type="2d" file="t{col}.png"/><material name="b{col}" texture="t{col}" specular=".04" shininess=".25"/>'
        for row in range(3):
            world += f'<geom type="box" pos="{(col - 1.5) * 0.8} {0.8 - row * 0.8} -.01" size=".4 .4 .01" material="b{col}" rgba="1 1 1 1"/>'
    for i, color in enumerate(COLORS):
        assets += f'<material name="m{i}" rgba="{fmt(color)} 1" specular=".85" shininess=".24"/>'
    for i, p in enumerate(parts):
        k, x, y, a, v = p.kind, p.x, p.y, p.angle, p.variant
        mat = ([0, 1, 2, 5], [1, 3, 4, 5], [3, 4, 1, 0])[k][i % 4]
        z = 0.006 if k == 2 else 0
        # A small pitch puts the tip and head of the screw near the table.
        rot = f"0 {1.57 - 0.003 / (0.022 + 0.008 * v)} {a}" if k == 2 else f"0 0 {a}"
        name = ["coin", "nut", "screw"][k] + str(v)
        world += f'<geom name="p{i}" type="mesh" mesh="{name}" material="m{mat}" pos="{x} {y} {z - 0.0015 if k == 2 else z}" euler="{rot}"/>'
        if k == 0:
            # Raised stamped denomination using seven-segment strokes.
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
                world += f'<geom type="box" pos="{x + 0.001 * (dx * cos(a) - dy * sin(a))} {y + 0.001 * (dx * sin(a) + dy * cos(a))} .00213" size="{sx} {sy} .00019" euler="0 0 {a}" rgba=".33 .27 .19 1"/>'
    xml = f'''<mujoco><compiler angle="radian" eulerseq="XYZ"/>
    <visual><global offwidth="{cfg["width"]}" offheight="{cfg["height"]}"/>
    <quality offsamples="2" shadowsize="{cfg["shadow_size"]}"/>
    <map znear=".002" zfar="4" shadowclip="1.15" />
    <headlight ambient=".42 .42 .44" diffuse=".18 .18 .18" specular=".12 .12 .12"/></visual>
    <asset>{assets}</asset><worldbody>
    <light type="directional" pos="0 0 2" dir=".45 -.55 -1" diffuse=".51 .49 .46" specular=".8 .8 .8" castshadow="true"/>
    <camera name="inspection" fovy="45" pos="0 0 .32"/>{world}</worldbody></mujoco>'''
    return xml, files, parts
