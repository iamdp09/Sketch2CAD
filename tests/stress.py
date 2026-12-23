"""Harder sketches used to find weak spots (not pass/fail tests).

Each returns (name, path, kwargs for convert, what a good result would be).
"""

from pathlib import Path

import cv2
import numpy as np

INK = (30, 30, 30)


def _canvas(w, h):
    return np.full((h, w, 3), 255, np.uint8)


def _save(img, out_dir, name, ext=".png", **kw):
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{name}{ext}"
    params = [cv2.IMWRITE_JPEG_QUALITY, kw["quality"]] if ext == ".jpg" else []
    cv2.imwrite(str(p), img, params)
    return p


def _poly(img, pts, closed, w):
    cv2.polylines(img, [np.round(np.asarray(pts) * 16).astype(np.int32)], closed, INK, w,
                  cv2.LINE_AA, shift=4)


def rotated_rect(d):
    img = _canvas(1000, 900)
    c, a = np.array([500, 450]), np.radians(20)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    pts = (np.array([[-300, -200], [300, -200], [300, 200], [-300, 200]]) @ R.T) + c
    _poly(img, pts, True, 5)
    return "rotated_rect", _save(img, d, "rotated_rect"), dict(width_in=60.0, mode="width"), "4 lines"


def thin_lines(d):
    img = _canvas(1000, 700)
    cv2.rectangle(img, (100, 100), (900, 600), INK, 1, cv2.LINE_AA)
    cv2.circle(img, (500, 350), 150, INK, 1, cv2.LINE_AA)
    return "thin_lines_1px", _save(img, d, "thin_lines"), dict(width_in=48.0, height_in=30.0), \
        "4 lines + 1 circle"


def thick_lines(d):
    img = _canvas(1000, 700)
    cv2.rectangle(img, (100, 100), (900, 600), INK, 16, cv2.LINE_AA)
    cv2.circle(img, (500, 350), 150, INK, 16, cv2.LINE_AA)
    return "thick_lines_16px", _save(img, d, "thick_lines"), dict(width_in=48.0, height_in=30.0), \
        "4 lines + 1 circle"


def jpeg_noisy(d):
    rng = np.random.default_rng(3)
    img = _canvas(1200, 900)
    cv2.rectangle(img, (100, 100), (1100, 800), INK, 5, cv2.LINE_AA)
    cv2.line(img, (650, 100), (650, 800), INK, 5, cv2.LINE_AA)
    cv2.line(img, (100, 450), (650, 450), INK, 5, cv2.LINE_AA)
    img = np.clip(img.astype(float) + rng.normal(0, 12, img.shape), 0, 255).astype(np.uint8)
    for _ in range(40):  # dust specks
        x, y = rng.integers(0, 1200), rng.integers(0, 900)
        cv2.circle(img, (int(x), int(y)), 1, INK, -1)
    return "jpeg_noisy_plan", _save(img, d, "jpeg_noisy", ".jpg", quality=40), \
        dict(width_in=480.0, height_in=336.0), "6 lines"


def door_plan(d):
    # room with a door opening in the bottom wall, a door leaf and a quarter-circle swing
    img = _canvas(1100, 900)
    _poly(img, [[400, 800], [100, 800], [100, 100], [1000, 100], [1000, 800], [600, 800]], False, 5)
    cv2.line(img, (400, 800), (400, 600), INK, 5, cv2.LINE_AA)                 # door leaf
    cv2.ellipse(img, (400, 800), (200, 200), 0, 270, 360, INK, 3, cv2.LINE_AA)  # swing
    return "door_plan", _save(img, d, "door_plan"), dict(width_in=360.0, height_in=280.0), \
        "lines + 1 quarter arc"


def hand_wobble(d):
    rng = np.random.default_rng(7)
    img = _canvas(1000, 700)
    corners = np.array([[100, 100], [900, 100], [900, 600], [100, 600], [100, 100]], float)
    pts = []
    for a, b in zip(corners[:-1], corners[1:]):
        t = np.linspace(0, 1, 200)[:, None]
        seg = a + t * (b - a)
        n = np.array([-(b - a)[1], (b - a)[0]]) / np.linalg.norm(b - a)
        wob = 2.0 * np.sin(t * np.pi * rng.uniform(2, 5)) + rng.normal(0, 0.4, t.shape)
        pts.append(seg + wob * n)
    _poly(img, np.vstack(pts), True, 4)
    return "hand_wobble_rect", _save(img, d, "hand_wobble"), dict(width_in=48.0, height_in=30.0), \
        "4 lines"


def small_circles(d):
    img = _canvas(900, 400)
    for i, r in enumerate([8, 12, 20, 35, 60]):
        cv2.circle(img, (80 + i * 170, 200), r, INK, 3, cv2.LINE_AA)
    return "small_circles", _save(img, d, "small_circles"), dict(width_in=60.0, mode="width"), \
        "5 circles"


def ellipse(d):
    img = _canvas(1000, 700)
    cv2.ellipse(img, (500, 350), (350, 200), 0, 0, 360, INK, 5, cv2.LINE_AA)
    return "ellipse", _save(img, d, "ellipse"), dict(width_in=70.0, height_in=40.0), \
        "1 spline (or a few arcs)"


def tangent_circle_line(d):
    img = _canvas(1000, 700)
    cv2.line(img, (100, 550), (900, 550), INK, 5, cv2.LINE_AA)
    cv2.circle(img, (500, 350), 200, INK, 5, cv2.LINE_AA)
    return "circle_on_line", _save(img, d, "circle_on_line"), dict(width_in=80.0, mode="width"), \
        "1 line + 1 circle"


ALL = [rotated_rect, thin_lines, thick_lines, jpeg_noisy, door_plan, hand_wobble,
       small_circles, ellipse, tangent_circle_line]
