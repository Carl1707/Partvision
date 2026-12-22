import os
import sys

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")
elif sys.platform == "win32":
    os.environ.setdefault("MUJOCO_GL", "glfw")
import cv2
import mujoco as mj
import numpy as np

from partvision.simulation.ground_truth import Projector
from partvision.simulation.scene_builder import build
from partvision.simulation.table import TILE
from partvision.simulation.trajectory import Motion


class SimulationCamera:
    def __init__(self, cfg):
        x, assets, parts = build(cfg, cfg["seed"])
        self.m = m = mj.MjModel.from_xml_string(x, assets)
        self.d = d = mj.MjData(m)
        mj.mj_forward(m, d)
        self.gt = Projector(m, d, parts)
        mj.mj_forward(m, d)
        self.motion = Motion()
        self.visible = mj.MjvOption()
        self.visible.geomgroup[1] = 0
        self.centers = d.geom_xpos[12:, :2].copy()
        self.w, self.h = cfg["width"], cfg["height"]
        self.r = mj.Renderer(m, height=self.h, width=self.w, max_geom=m.ngeom + 10)
        from OpenGL.GL import GL_RENDERER, glGetString

        self.device = (glGetString(GL_RENDERER) or b"OpenGL").decode(errors="replace")
        self.lut = None
        self.rng = np.random.default_rng(cfg["seed"])
        self.noise = (
            self.rng.normal(128, 5, (self.h * 2, self.w, 3))
            .clip(0, 255)
            .astype("uint8")
        )

    def read(self, dt, opt):
        xy, h, a, quad = self.motion.step(dt, opt)
        self.m.cam_pos[0] = [xy[0], xy[1] - h * np.tan(a), h]
        self.m.cam_quat[0] = [np.cos(a / 2), np.sin(a / 2), 0, 0]
        mj.mj_forward(self.m, self.d)
        # Keep table tiles and a 6 cm guard band for shadows and edge objects.
        self.m.geom_group[12:] = (
            (self.centers < quad.min(0) - 0.06) | (self.centers > quad.max(0) + 0.06)
        ).any(1)
        self.r.update_scene(self.d, camera=0, scene_option=self.visible)
        bgr = cv2.cvtColor(self.r.render(), cv2.COLOR_RGB2BGR)
        # Spatial exposure varies with the table coordinate of each scanline.
        y = xy[1]
        v = np.linspace(1, -1, self.h) * np.tan(np.pi / 8)
        world_y = y + h * v / (np.cos(a) * (np.cos(a) - v * np.sin(a)))
        gain = opt["gain"] * (
            0.95
            + 0.125
            * (
                np.tanh((world_y - TILE / 2) / 0.08)
                + np.tanh((world_y + TILE / 2) / 0.08)
            )
        )
        if np.ptp(gain) < 0.004:
            key = round(gain.mean(), 3)
            if self.lut is None or self.lut[0] != key:
                self.lut = (key, np.clip(np.arange(256) * key, 0, 255).astype("uint8"))
            bgr = cv2.LUT(bgr, self.lut[1])
        else:
            # Blend quantized exposures in contiguous row bands.
            q = np.rint(gain * 128) / 128
            for rows in np.split(np.arange(self.h), np.where(np.diff(q) != 0)[0] + 1):
                dst = bgr[rows[0] : rows[-1] + 1]
                cv2.convertScaleAbs(dst, dst, alpha=float(q[rows[0]]))
        if opt["mode"] == 3:
            offset = self.rng.integers(self.h)
            bgr = cv2.blur(bgr, (7, 1))
            bgr = cv2.addWeighted(
                bgr,
                1 + 0.22 * np.sin(self.motion.distance * 7),
                self.noise[offset : offset + self.h],
                1,
                -128,
            )
        meta = {
            "xy": xy,
            "quad": quad,
            "height": h,
            "angle": np.degrees(a),
            "camera": self.d.cam_xpos[0].copy(),
            "centers": self.gt.xy,
            "device": self.device,
        }

        if opt.get("include_truth", True):
            mask = self.gt.segment(self.r)
            meta.update(
                self.gt.project(self.d, self.w, self.h, quad, mask, self.render_group)
            )
        return bgr, meta

    def render_group(self, ids):
        groups = self.m.geom_group
        original = groups.copy()
        try:
            groups[:] = ~np.isin(self.m.geom_bodyid, ids)
            self.r.update_scene(self.d, camera=0, scene_option=self.visible)
            return self.gt.segment(self.r)
        finally:
            groups[:] = original
            self.r.update_scene(self.d, camera=0, scene_option=self.visible)

    def close(self):
        self.r.close()
