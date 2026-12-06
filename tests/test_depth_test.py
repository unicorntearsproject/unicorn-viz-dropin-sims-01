"""Sim Showcase meshes are depth-tested (audit 2026-11-27, P2-4).

Without ``DEPTH_TEST`` triangles covered each other in file order, so far
faces showed through near ones (48-58 % of each robot's pixels were wrong).
With depth testing the picture no longer depends on the order the triangles
are submitted in: reversing the index buffer must leave the frame unchanged.

Rendered offscreen through EGL; skips when no GL context or no OpenUSD.  No
window is opened.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

moderngl = pytest.importorskip('moderngl')

_SRC = Path(__file__).resolve().parents[1] / 'sim_showcase.py'
_W, _H = 480, 270


def _load():
    spec = importlib.util.spec_from_file_location('sims_depth_test_mod', _SRC)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope='module')
def gl():
    try:
        ctx = moderngl.create_standalone_context(require=330, backend='egl')
    except Exception as exc:  # no EGL / no GPU here
        pytest.skip(f'no offscreen GL context: {exc}')
    color = ctx.texture((_W, _H), 4)
    depth = ctx.depth_renderbuffer((_W, _H))
    fbo = ctx.framebuffer(color_attachments=[color], depth_attachment=depth)
    yield ctx, fbo
    fbo.release()
    depth.release()
    color.release()
    ctx.release()


class _RecordingCtx:
    """Forward everything to the real context; record enable/disable calls."""

    def __init__(self, ctx, log: list) -> None:
        object.__setattr__(self, '_ctx', ctx)
        object.__setattr__(self, '_log', log)

    def enable(self, flag) -> None:
        self._log.append(('enable', flag))
        self._ctx.enable(flag)

    def disable(self, flag) -> None:
        self._log.append(('disable', flag))
        self._ctx.disable(flag)

    def __getattr__(self, name):
        return getattr(self._ctx, name)

    def __setattr__(self, name, value) -> None:
        setattr(self._ctx, name, value)


def _frame(ctx, fbo, effect) -> np.ndarray:
    fbo.use()
    ctx.viewport = (0, 0, _W, _H)
    ctx.disable(moderngl.DEPTH_TEST)  # what core does before effects run
    ctx.clear(0.0, 0.0, 0.0, 1.0, depth=1.0)
    effect.render()
    raw = fbo.read(components=3)
    return np.frombuffer(raw, np.uint8).reshape(_H, _W, 3).astype(int)


@pytest.fixture()
def robot(gl):
    ctx, _fbo = gl
    ss = _load()
    if not ss._usd_scene._USD:  # noqa: SLF001 - availability flag
        pytest.skip('OpenUSD (pxr) not installed')
    # Only the bundled scenes, so a machine's downloaded packs can't change
    # which group this activation picks.
    bundled = _SRC.parent / 'scenes'
    ss.SimShowcase._scene_dirs = classmethod(lambda cls, cfg: [bundled])
    effect = ss.SimShowcase(ctx, _W, _H, {'dance': 0})
    names = [sc.name for sc in effect._scenes]
    idx = next((i for i, n in enumerate(names) if 'quadruped' in n and
                effect._scenes[i].vert_count), None)
    if idx is None:
        effect.destroy()
        pytest.skip(f'robot_quadruped scene not loaded: {names}')
    effect._current = idx
    effect._fade = 1.0
    effect.time = 50.0
    effect._cam_time = 12.0
    effect._orbit = 3.0
    yield effect
    effect.destroy()


def test_mesh_picture_does_not_depend_on_triangle_order(gl, robot):
    ctx, fbo = gl
    scene = robot._scenes[robot._current]
    first = _frame(ctx, fbo, robot)
    covered = int((first.sum(2) > 0).sum())
    assert covered > 1000, 'scene drew almost nothing'
    tris = np.frombuffer(scene.ibo.read(), np.uint32).reshape(-1, 3)
    scene.ibo.write(np.ascontiguousarray(tris[::-1]).tobytes())
    try:
        second = _frame(ctx, fbo, robot)
    finally:
        scene.ibo.write(np.ascontiguousarray(tris).tobytes())
    differ = int((np.abs(first - second).sum(2) > 24).sum())
    share = differ / covered
    assert share < 0.02, f'{share:.0%} of covered pixels depend on triangle order'


def test_render_leaves_depth_test_off(gl, robot):
    ctx, fbo = gl
    calls: list = []
    robot.ctx = _RecordingCtx(ctx, calls)
    _frame(ctx, fbo, robot)
    depth = [op for op, flag in calls if flag == moderngl.DEPTH_TEST]
    assert depth == ['enable', 'disable']
