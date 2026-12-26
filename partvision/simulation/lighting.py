"""Bake a soft, stationary floor shadow from the seated world-space meshes."""

import cv2
import numpy as np

from .table import TILE, zone

# Horizontal travel per metre towards the table, corresponding to 9 degrees.
LIGHT_XY = (0.10, -0.12)
PENUMBRA_M = 0.0019
OPACITY = 0.105


def bake_shadows(model, geometry):
    """Modify only RGB table textures, before MuJoCo uploads them to the GPU."""
    tiles = {}
    for row in range(3):
        for col in range(4):
            tex = model.texture(f"t{col}_{row}").id
            n = int(model.tex_width[tex])
            start = model.tex_adr[tex]
            rgb = model.tex_data[start : start + n * n * 3].reshape(n, n, 3)
            tiles[col, row] = (rgb, np.zeros((n, n), np.uint8))

    for part, vertices, faces in zip(geometry.parts, geometry.verts, geometry.faces):
        col, row = zone(part.x, part.y)
        _, mask = tiles[col, row]
        # Texture origin is the upper left. Layout reserves a margin at tile edges.
        xy = vertices[:, :2] + vertices[:, 2:] * LIGHT_XY
        uv = (xy / TILE - [col - 2, 1.5 - row]) * [1, -1]
        pixels = np.rint(uv * len(mask) - 0.5).astype(np.int32)
        triangles = pixels[faces]
        a, b, c = triangles.transpose(1, 0, 2)
        # Skip backfaces and sub-texel triangles. Union keeps real holes open.
        u, v = b - a, c - a
        front = u[:, 0] * v[:, 1] < u[:, 1] * v[:, 0]
        for tri in triangles[front]:
            cv2.fillConvexPoly(mask, tri, 255)

    for rgb, mask in tiles.values():
        soft = cv2.GaussianBlur(mask, (0, 0), PENUMBRA_M * len(mask) / TILE)
        gain = 1.0 - soft.astype(np.float32) * (OPACITY / 255)
        rgb[:] = np.rint(rgb * gain[:, :, None]).astype(np.uint8)
