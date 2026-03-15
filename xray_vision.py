import cv2
import mediapipe as mp
import numpy as np
import os
import random

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

CAMERA_INDEX    = 0
MODELS_DIR      = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
BG_ALPHA        = 0.45
INSIDE_ALPHA    = 0.18
FACE_LINE_THICKNESS = 1
FACE_BIG_LINES      = 2
FACE_DOT_R          = 2
GLOW_PASSES     = 4
GLOW_KERNEL     = 19
COL_TESS        = (0, 230, 180)
COL_CONTOUR     = (0, 255, 255)
COL_IRIS        = (60, 200, 255)
COL_HAND        = (0, 160, 255)
COL_DOT         = (200, 255, 255)
COL_RING        = (0, 255, 200)
SNAP_DIST_PX    = 50
MAX_PARTICLES   = 400

HAND_CONN = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17),
]
FACE_OVAL = [
    (10,338),(338,297),(297,332),(332,284),(284,251),(251,389),(389,356),
    (356,454),(454,323),(323,361),(361,288),(288,397),(397,365),(365,379),
    (379,378),(378,400),(400,377),(377,152),(152,148),(148,176),(176,149),
    (149,150),(150,136),(136,172),(172,58),(58,132),(132,93),(93,234),
    (234,127),(127,162),(162,21),(21,54),(54,103),(103,67),(67,109),(109,10),
]
FACE_L_EYE = [
    (263,249),(249,390),(390,373),(373,374),(374,380),(380,381),(381,382),
    (382,362),(362,398),(398,384),(384,385),(385,386),(386,387),(387,388),
    (388,466),(466,263),
]
FACE_R_EYE = [
    (33,7),(7,163),(163,144),(144,145),(145,153),(153,154),(154,155),(155,133),
    (133,173),(173,157),(157,158),(158,159),(159,160),(160,161),(161,246),(246,33),
]
FACE_L_BROW = [
    (276,283),(283,282),(282,295),(295,285),(285,300),(300,293),(293,334),(334,296),(296,336),
]
FACE_R_BROW = [
    (46,53),(53,52),(52,65),(65,55),(55,70),(70,63),(63,105),(105,66),(66,107),
]
FACE_LIPS = [
    (61,146),(146,91),(91,181),(181,84),(84,17),(17,314),(314,405),(405,321),
    (321,375),(375,291),(61,185),(185,40),(40,39),(39,37),(37,0),(0,267),
    (267,269),(269,270),(270,409),(409,291),(78,95),(95,88),(88,178),(178,87),
    (87,14),(14,317),(317,402),(402,318),(318,324),(324,308),(78,191),(191,80),
    (80,81),(81,82),(82,13),(13,312),(312,311),(311,310),(310,415),(415,308),
]
FACE_NOSE = [
    (168,6),(6,197),(197,195),(195,5),(5,4),(4,1),(1,19),(19,94),(94,2),
    (98,129),(129,49),(49,131),(131,134),(134,51),(51,5),
    (294,358),(358,279),(279,360),(360,363),(363,281),(281,5),
]
FACE_TESS_EXTRA = [
    (0,17),(0,37),(0,267),(4,5),(4,195),(5,195),(6,197),(6,168),
    (39,37),(40,39),(185,40),(0,11),(0,12),(11,302),(12,303),
    (37,72),(72,38),(38,82),(82,13),(13,312),(312,308),(308,415),(415,310),
    (269,270),(267,269),(291,409),(409,270),(291,375),(375,321),(321,405),
    (405,314),(314,17),(17,84),(84,181),(181,91),(91,146),(146,61),
    (70,63),(63,105),(105,66),(66,107),(107,9),(9,8),(8,55),(55,65),
    (300,293),(293,334),(334,296),(296,336),(336,285),(285,295),(295,282),
    (151,9),(151,10),(151,108),(151,337),(151,299),(10,9),(109,108),(338,337),
    (108,69),(69,104),(104,54),(54,103),(103,67),(67,109),
    (337,299),(299,333),(333,297),(297,338),
    (127,34),(34,139),(139,162),(162,127),(356,454),(454,323),(323,361),(361,288),
    (173,133),(155,154),(154,153),(153,145),(145,144),(144,163),(163,7),(7,33),
    (398,362),(362,382),(382,381),(381,380),(380,374),(374,373),(373,390),(390,249),(249,263),
    (246,161),(161,160),(160,159),(159,158),(158,157),(157,173),
    (466,388),(388,387),(387,386),(386,385),(385,384),(384,398),
]
FACE_L_IRIS = [(474,475),(475,476),(476,477),(477,474)]
FACE_R_IRIS = [(469,470),(470,471),(471,472),(472,469)]
FACE_CONTOURS = FACE_OVAL + FACE_L_EYE + FACE_R_EYE + FACE_L_BROW + FACE_R_BROW + FACE_LIPS + FACE_NOSE


_HEART_PTS_CACHE = {}

def heart_polygon(cx, cy, size):
    key = size
    if key not in _HEART_PTS_CACHE:
        t  = np.linspace(0, 2 * np.pi, 60)
        xs = 16 * np.sin(t) ** 3
        ys = -(13*np.cos(t) - 5*np.cos(2*t) - 2*np.cos(3*t) - np.cos(4*t))
        scale = size / 16.0
        _HEART_PTS_CACHE[key] = (xs * scale, ys * scale)
    bxs, bys = _HEART_PTS_CACHE[key]
    pts = np.stack([
        (cx + bxs).astype(np.int32),
        (cy + bys).astype(np.int32)
    ], axis=1)
    return pts


class FireParticle:
    __slots__ = ('x','y','vx','vy','life','decay','size')

    def __init__(self, x, y):
        self.x     = float(x) + random.uniform(-8, 8)
        self.y     = float(y)
        self.vx    = random.uniform(-3.0, 3.0)
        self.vy    = random.uniform(5, 14)
        self.life  = 1.0
        self.decay = random.uniform(0.025, 0.06)
        self.size  = random.uniform(8, 22)

    def update(self):
        self.x    += self.vx
        self.y    -= self.vy
        self.vy   *= 0.96
        self.vx   += random.uniform(-0.6, 0.6)
        self.life -= self.decay
        self.size  = max(2, self.size - 0.25)

    def alive(self):
        return self.life > 0

    def bgr_alpha(self):
        l = max(0.0, self.life)
        if l > 0.65:
            t = (l - 0.65) / 0.35
            b, g, r = int(255*t), 255, 255
        elif l > 0.35:
            t = (l - 0.35) / 0.30
            b, g, r = 0, int(165 + 90*t), 255
        elif l > 0.12:
            t = (l - 0.12) / 0.23
            b, g, r = 0, int(165*t), 255
        else:
            t = l / 0.12
            b, g, r = 0, 0, int(200*t)
        alpha = min(l, 1.0)
        return (b, g, r), alpha


class HeartParticle:
    __slots__ = ('x','y','vx','vy','life','decay','size','sway','sway_t')

    def __init__(self, x, y):
        self.x      = float(x) + random.uniform(-15, 15)
        self.y      = float(y)
        self.vx     = random.uniform(-1.0, 1.0)
        self.vy     = random.uniform(3.5, 7.0)
        self.life   = 1.0
        self.decay  = random.uniform(0.012, 0.030)
        self.size   = random.randint(12, 26)
        self.sway   = random.uniform(0.8, 2.0)
        self.sway_t = random.uniform(0, 6.28)

    def update(self):
        self.sway_t += 0.12
        self.x       += self.vx + np.sin(self.sway_t) * self.sway
        self.y       -= self.vy
        self.vy      *= 0.985
        self.life    -= self.decay

    def alive(self):
        return self.life > 0

    def alpha(self):
        return min(self.life, 1.0)


def load_landmarkers():
    face_path = os.path.join(MODELS_DIR, "face_landmarker.task")
    hand_path = os.path.join(MODELS_DIR, "hand_landmarker.task")
    for p in [face_path, hand_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Model missing: {p}")
    fl = mp_vision.FaceLandmarker.create_from_options(
        mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=face_path),
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=2,
            min_face_detection_confidence=0.45,
            min_face_presence_confidence=0.45,
            min_tracking_confidence=0.45,
            running_mode=mp_vision.RunningMode.VIDEO,
        )
    )
    hl = mp_vision.HandLandmarker.create_from_options(
        mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=hand_path),
            num_hands=2,
            min_hand_detection_confidence=0.45,
            min_hand_presence_confidence=0.45,
            min_tracking_confidence=0.45,
            running_mode=mp_vision.RunningMode.VIDEO,
        )
    )
    return fl, hl


def to_px(lms, h, w):
    return np.array([(int(l.x * w), int(l.y * h)) for l in lms], dtype=np.int32)


def draw_face(canvas, lms, h, w):
    pts = to_px(lms, h, w)
    n   = len(pts)
    for p1, p2 in FACE_TESS_EXTRA:
        if p1 < n and p2 < n:
            cv2.line(canvas, pts[p1], pts[p2], COL_TESS, FACE_LINE_THICKNESS, cv2.LINE_AA)
    for p1, p2 in FACE_CONTOURS:
        if p1 < n and p2 < n:
            cv2.line(canvas, pts[p1], pts[p2], COL_CONTOUR, FACE_BIG_LINES, cv2.LINE_AA)
    for p1, p2 in FACE_L_IRIS + FACE_R_IRIS:
        if p1 < n and p2 < n:
            cv2.line(canvas, pts[p1], pts[p2], COL_IRIS, FACE_BIG_LINES, cv2.LINE_AA)
    for pt in pts:
        cv2.circle(canvas, tuple(pt), FACE_DOT_R, COL_DOT, -1, cv2.LINE_AA)


def draw_hand(canvas, lms, h, w):
    pts = to_px(lms, h, w)
    for p1, p2 in HAND_CONN:
        cv2.line(canvas, pts[p1], pts[p2], COL_HAND, 2, cv2.LINE_AA)
    for pt in pts:
        cv2.circle(canvas, tuple(pt), 3, (255, 255, 255), -1, cv2.LINE_AA)


def add_glow(img):
    g = img.copy()
    for _ in range(GLOW_PASSES):
        b = cv2.GaussianBlur(g, (GLOW_KERNEL, GLOW_KERNEL), 0)
        g = cv2.addWeighted(g, 0.65, b, 0.55, 0)
    return cv2.addWeighted(img, 1.0, g, 0.7, 0)


def ellipse_mask(h, w, pts_list, feather=80):
    mask = np.zeros((h, w), dtype=np.float32)
    if not pts_list:
        return mask
    if len(pts_list) == 1:
        cx, cy = pts_list[0]
        Y, X   = np.ogrid[:h, :w]
        dist   = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2).astype(np.float32)
        return np.clip(1.0 - (dist - 130 + feather) / feather, 0.0, 1.0)
    (x1, y1), (x2, y2) = pts_list[0], pts_list[1]
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    ax = max(abs(x2 - x1) // 2, 40) + feather
    ay = max(abs(y2 - y1) // 2, 40) + feather
    cv2.ellipse(mask, (cx, cy), (ax, ay), 0, 0, 360, 1.0, -1)
    k = feather | 1
    mask = cv2.GaussianBlur(mask, (k * 2 + 1, k * 2 + 1), feather * 0.6)
    return np.clip(mask, 0.0, 1.0)


def draw_fire_particles(frame, particles):
    overlay = np.zeros_like(frame, dtype=np.uint8)
    for p in particles:
        col, alpha = p.bgr_alpha()
        r = int(p.size)
        if r < 1:
            continue
        x, y = int(p.x), int(p.y)
        if 0 <= x < frame.shape[1] and 0 <= y < frame.shape[0]:
            cv2.circle(overlay, (x, y), r, col, -1, cv2.LINE_AA)
    blurred  = cv2.GaussianBlur(overlay, (15, 15), 0)
    combined = cv2.addWeighted(overlay, 1.0, blurred, 0.6, 0)
    mask     = cv2.cvtColor(combined, cv2.COLOR_BGR2GRAY)
    _, mask  = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)
    mask_3   = cv2.merge([mask, mask, mask])
    np.copyto(frame, cv2.add(frame, combined), where=mask_3 > 0)


def draw_heart_particles(frame, particles):
    overlay = frame.copy()
    for p in particles:
        a = p.alpha()
        if a <= 0:
            continue
        cx, cy = int(p.x), int(p.y)
        pts    = heart_polygon(cx, cy, p.size)
        r_val  = 255
        g_val  = int(20 + 60 * (1 - a))
        b_val  = int(30 + 80 * (1 - a))
        cv2.fillPoly(overlay, [pts], (b_val, g_val, r_val))
        cv2.polylines(overlay, [pts], True, (180, 20, 255), 1, cv2.LINE_AA)
    cv2.addWeighted(frame, 0.4, overlay, 0.6, 0, frame)


def main():
    face_lm, hand_lm = load_landmarkers()

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("[ERROR] Cannot open camera.")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    fire_particles  = []
    heart_particles = []
    fullscreen      = False
    ts              = 0

    win = "X-Ray Vision | Q=Quit  F=Fullscreen"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 720)

    print("X-RAY VISION — Running!")
    print("LEFT hand pinch  = Fire")
    print("RIGHT hand pinch = Hearts")
    print("Both index fingers = X-ray area")
    print("Q=Quit  F=Fullscreen")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mpimg = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts   += 1

        face_res = face_lm.detect_for_video(mpimg, ts)
        hand_res = hand_lm.detect_for_video(mpimg, ts)

        xray = np.zeros_like(frame, dtype=np.uint8)
        if face_res.face_landmarks:
            for fl in face_res.face_landmarks:
                draw_face(xray, fl, h, w)

        finger_pts = []

        pinch_events = []

        if hand_res.hand_landmarks and hand_res.handedness:
            for hl, hedness in zip(hand_res.hand_landmarks, hand_res.handedness):
                draw_hand(xray, hl, h, w)

                ix = int(hl[8].x * w)
                iy = int(hl[8].y * h)
                finger_pts.append((ix, iy))

                tx   = int(hl[4].x * w)
                ty   = int(hl[4].y * h)
                dist = np.hypot(ix - tx, iy - ty)

                hand_label = hedness[0].category_name

                if dist < SNAP_DIST_PX:
                    pinch_events.append((hand_label, ix, iy))

        if len(finger_pts) < 2:
            for hand_label, ix, iy in pinch_events:
                if hand_label == "Left":
                    if len(fire_particles) < MAX_PARTICLES:
                        for _ in range(random.randint(6, 12)):
                            fire_particles.append(FireParticle(ix, iy))
                else:
                    if len(heart_particles) < MAX_PARTICLES:
                        if random.random() < 0.35:
                            heart_particles.append(HeartParticle(ix, iy))

        fire_particles  = [p for p in fire_particles  if p.alive()]
        heart_particles = [p for p in heart_particles if p.alive()]
        for p in fire_particles:
            p.update()
        for p in heart_particles:
            p.update()

        dim_bg = cv2.addWeighted(frame, BG_ALPHA, np.zeros_like(frame), 1 - BG_ALPHA, 0)

        if finger_pts:
            glowing = add_glow(xray)
            mask_2d = ellipse_mask(h, w, finger_pts[:2])
            mask_3  = np.stack([mask_2d] * 3, axis=-1)
            inside  = cv2.addWeighted(
                (frame * INSIDE_ALPHA).astype(np.uint8), 1.0, glowing, 1.0, 0
            )
            output  = (dim_bg * (1 - mask_3) + inside * mask_3).astype(np.uint8)
            for px, py in finger_pts[:2]:
                cv2.circle(output, (px, py), 10, COL_RING, 2, cv2.LINE_AA)
                cv2.circle(output, (px, py), 4, (255, 255, 255), -1, cv2.LINE_AA)
            if len(finger_pts) >= 2:
                cv2.line(output, finger_pts[0], finger_pts[1], COL_RING, 1, cv2.LINE_AA)
        else:
            output = dim_bg.copy()

        if fire_particles:
            draw_fire_particles(output, fire_particles)
        if heart_particles:
            draw_heart_particles(output, heart_particles)

        hud = [
            ("X-RAY VISION",                                     (0, 255, 200), 0.9),
            ("Left pinch=Fire  |  Right pinch=Hearts",           (255, 120, 180), 0.50),
            ("Both index fingers=X-ray | Q=Quit | F=Fullscreen", (160, 160, 160), 0.45),
        ]
        for i, (txt, col, sz) in enumerate(hud):
            y = 32 + i * 26
            cv2.putText(output, txt, (14, y), cv2.FONT_HERSHEY_SIMPLEX, sz, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(output, txt, (14, y), cv2.FONT_HERSHEY_SIMPLEX, sz, col,        1, cv2.LINE_AA)

        cv2.imshow(win, output)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break
        elif key == ord('f'):
            fullscreen = not fullscreen
            cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)

    cap.release()
    cv2.destroyAllWindows()
    face_lm.close()
    hand_lm.close()
    print("Closed.")


if __name__ == "__main__":
    main()
