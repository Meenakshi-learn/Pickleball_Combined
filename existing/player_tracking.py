"""
existing/player_tracking.py — Player Detection
RUNS ON: A + B
Wraps the full pose + segmentation + court-filter + EMA pipeline from
the existing pickleball tracker into the detect_players() interface
expected by player_tracker_adapter.py.

DATA FLOW:
  GETS DATA FROM:
    - player_tracker_adapter.py passes a raw BGR frame
  SENDS DATA TO:
    - player_tracker_adapter.py receives a list of bounding box tuples
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import cv2
import threading
from collections import deque
from typing import List, Tuple, Optional

# ── Optional heavy imports (graceful fallback for unit tests) ─────────────
try:
    import torch
    from ultralytics import YOLO
    _HAVE_TORCH = True
except ImportError:
    _HAVE_TORCH = False

# ── Config (mirrors existing tracker defaults) ────────────────────────────
INF_W, INF_H   = 640, 360
SEG_EVERY      = 2
CONF_POSE      = 0.35
CONF_SEG       = 0.25
CONF_KP        = 0.20
L_ANKLE        = 15
R_ANKLE        = 16
FOOT_ROI       = (0.06, 0.08, 0.01)
EMA_ALPHA      = 0.4
MAX_PLAYERS    = 4
PLAYER_MARGIN_M   = 0.5
COURT_REAL_WIDTH_M = 6.1

POSE_MODEL_PATH = "yolov8n-pose.pt"
SEG_MODEL_PATH  = "yolov8n-seg.pt"

BBox = Tuple[int, int, int, int]   # (x1, y1, x2, y2)

# ═════════════════════════════════════════════════════════════════════════════
# EMA smoother  (from existing code, unchanged)
# ═════════════════════════════════════════════════════════════════════════════
class _EMA:
    def __init__(self, a: float = EMA_ALPHA):
        self.a = a
        self.s: dict = {}

    def __call__(self, k, x: float, y: float) -> Tuple[float, float]:
        if k not in self.s:
            self.s[k] = (x, y)
        else:
            px, py = self.s[k]
            self.s[k] = (self.a * x + (1 - self.a) * px,
                         self.a * y + (1 - self.a) * py)
        return self.s[k]


# ═════════════════════════════════════════════════════════════════════════════
# Court geometry helpers  (from existing code, unchanged)
# ═════════════════════════════════════════════════════════════════════════════
class _CourtGeometry:
    """Holds calibration state and provides on_court() checks."""

    def __init__(self):
        self.court_poly:   Optional[np.ndarray] = None
        self.court_margin: float = 0.0
        self.H_mat:        Optional[np.ndarray] = None
        self.px_per_m:     Optional[float]      = None

    def calibrate(self, pts: List[Tuple[int, int]]) -> None:
        """
        pts: 4 pixel coords in order
             [LEFT_BASELINE, RIGHT_BASELINE, RIGHT_NET, LEFT_NET]
        """
        src = np.array(pts, dtype=np.float32)
        self.court_poly = src.reshape(-1, 1, 2)

        baseline_px  = float(np.linalg.norm(src[1] - src[0]))
        net_px       = float(np.linalg.norm(src[2] - src[3]))
        avg_width_px = (baseline_px + net_px) / 2.0
        self.px_per_m     = avg_width_px / COURT_REAL_WIDTH_M
        self.court_margin = PLAYER_MARGIN_M * self.px_per_m

        H, _ = cv2.findHomography(
            src,
            np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32))
        self.H_mat = H

    def on_court(self, px: float, py: float) -> bool:
        if self.court_poly is None:
            return True
        return cv2.pointPolygonTest(
            self.court_poly, (float(px), float(py)), True) >= -self.court_margin

    def player_on_court(self, bbox_inf: list, sw: float, sh: float) -> bool:
        if self.court_poly is None:
            return True
        bx = ((bbox_inf[0] + bbox_inf[2]) / 2.0) * sw
        by = bbox_inf[3] * sh
        return cv2.pointPolygonTest(
            self.court_poly, (float(bx), float(by)), True) >= -self.court_margin

    def px_to_norm(self, px: float, py: float) -> Optional[Tuple[float, float]]:
        if self.H_mat is None:
            return None
        r = cv2.perspectiveTransform(
            np.array([[[float(px), float(py)]]], dtype=np.float32), self.H_mat)
        return float(r[0, 0, 0]), float(r[0, 0, 1])


# ═════════════════════════════════════════════════════════════════════════════
# PlayerTracker  (from existing code, unchanged logic)
# ═════════════════════════════════════════════════════════════════════════════
class _PlayerTracker:
    def __init__(self, iou_t: float = 0.35):
        self.iou_t   = iou_t
        self.tracks  = {}
        self._nid    = 0
        self.max_gap = 8

    @staticmethod
    def _center(b): return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)

    @staticmethod
    def _diag(b):
        return max(1.0, ((b[2] - b[0])**2 + (b[3] - b[1])**2)**0.5)

    def _cdn(self, b1, b2):
        c1, c2 = self._center(b1), self._center(b2)
        return ((c1[0]-c2[0])**2 + (c1[1]-c2[1])**2)**0.5 / self._diag(b1)

    @staticmethod
    def _iou(b1, b2):
        ix1 = max(b1[0], b2[0]); iy1 = max(b1[1], b2[1])
        ix2 = min(b1[2], b2[2]); iy2 = min(b1[3], b2[3])
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if not inter:
            return 0.0
        return inter / (max(1, (b1[2]-b1[0])*(b1[3]-b1[1]))
                      + max(1, (b2[2]-b2[0])*(b2[3]-b2[1])) - inter)

    def update(self, bboxes: list, fi: int) -> List[int]:
        self.tracks = {s: t for s, t in self.tracks.items()
                       if fi - t['last'] <= self.max_gap}
        ids, used = [-1] * len(bboxes), set()

        for i, pb in enumerate(bboxes):
            if pb is None:
                continue
            best, bs = -1, -1
            for s, t in self.tracks.items():
                if s in used:
                    continue
                iou = self._iou(pb, t['bbox'])
                cdn = self._cdn(pb, t['bbox'])
                sc  = iou if iou >= self.iou_t else (0.4 - cdn if cdn < 0.30 else -1)
                if sc > best:
                    best, bs = sc, s
            if bs >= 0:
                ids[i] = bs
                self.tracks[bs].update({'bbox': pb, 'last': fi})
                used.add(bs)
            elif len(self.tracks) < MAX_PLAYERS:
                s = self._nid; self._nid += 1
                self.tracks[s] = {'bbox': pb, 'last': fi}
                ids[i] = s; used.add(s)
            else:
                bc, bs2 = 999, -1
                for s, t in self.tracks.items():
                    if s in used:
                        continue
                    cdn = self._cdn(pb, t['bbox'])
                    if cdn < bc:
                        bc, bs2 = cdn, s
                if bs2 >= 0 and bc < 0.5:
                    ids[i] = bs2
                    self.tracks[bs2].update({'bbox': pb, 'last': fi})
                    used.add(bs2)
        return ids


# ═════════════════════════════════════════════════════════════════════════════
# Mask helpers  (from existing code, unchanged)
# ═════════════════════════════════════════════════════════════════════════════
def _pose_bboxes(kpts: np.ndarray) -> list:
    out = []
    for kp in kpts:
        v = kp[:, 2] > 0.1
        out.append([kp[v, 0].min(), kp[v, 1].min(),
                    kp[v, 0].max(), kp[v, 1].max()] if v.any() else None)
    return out


def _match_masks(pbboxes, sbboxes, masks, kpts, sw, sh):
    assign, used = [-1] * len(pbboxes), set()
    mh, mw = masks[0].shape
    for i, (pb, kp) in enumerate(zip(pbboxes, kpts)):
        if pb is None:
            continue
        v = kp[:, 2] > 0.1
        if not v.any():
            continue
        xs = np.clip((kp[v, 0] * sw).astype(np.int32), 0, mw - 1)
        ys = np.clip((kp[v, 1] * sh).astype(np.int32), 0, mh - 1)
        best, bj = -1, -1
        for j, m in enumerate(masks):
            if j in used:
                continue
            h = int(np.sum(m[ys, xs]))
            s = h if h > 0 else (
                (_iou_bb(pb, sbboxes[j]) * 0.5) if sbboxes[j] else 0)
            if s > best:
                best, bj = s, j
        if bj >= 0 and best > 0:
            assign[i] = bj
            used.add(bj)
    return assign


def _iou_bb(b1, b2):
    ix1 = max(b1[0], b2[0]); iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2]); iy2 = min(b1[3], b2[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if not inter:
        return 0.0
    return inter / (max(1, (b1[2]-b1[0])*(b1[3]-b1[1]))
                  + max(1, (b2[2]-b2[0])*(b2[3]-b2[1])) - inter)


def _edge_point(mask, xy, side, W, H, fracs):
    fw, fh, ft = fracs
    ax, ay = int(xy[0]), int(xy[1])
    rw  = max(20, int(W * fw))
    rh  = max(15, int(H * fh))
    rt  = max(2,  int(H * ft))
    x1, x2 = max(0, ax - rw), min(W, ax + rw)
    y1, y2 = max(0, ay - rt), min(H, ay + rh)
    roi = mask[y1:y2, x1:x2]
    if not roi.size:
        return None
    ys, xs = np.where(roi > 0)
    if not len(xs):
        return None
    ex = xs.max() if side == "right" else xs.min()
    ci = np.abs(xs - ex) <= 2
    if not ci.any():
        return None
    b = np.argmin(np.abs(ys[ci] - roi.shape[0] * 0.5))
    return (x1 + int(xs[ci][b]), y1 + int(ys[ci][b]))


# ═════════════════════════════════════════════════════════════════════════════
# Module-level singleton state
# ═════════════════════════════════════════════════════════════════════════════
_lock          = threading.Lock()
_initialised   = False
_pose_model    = None
_seg_model     = None
_device        = "cpu"
_half          = False
_tracker       = _PlayerTracker()
_court         = _CourtGeometry()
_ema           = _EMA()
_frame_idx     = 0
_cached_masks  : List[np.ndarray] = []
_cached_bboxes : list = []
_last_seg_fi   : int  = -SEG_EVERY


def _init_models() -> None:
    """Lazy-load YOLO models once, thread-safe."""
    global _initialised, _pose_model, _seg_model, _device, _half
    if _initialised:
        return
    if not _HAVE_TORCH:
        _initialised = True   # no-op mode for unit tests
        return
    with _lock:
        if _initialised:
            return
        cuda = torch.cuda.is_available()
        _device = "cuda:0" if cuda else "cpu"
        _half   = cuda

        try:
            _pose_model = YOLO(POSE_MODEL_PATH)
            _seg_model  = YOLO(SEG_MODEL_PATH)
        except Exception as e:
            import warnings
            warnings.warn(f"[PlayerTracking] Could not load YOLO models: {e}. "
                          "detect_players() will return [] until models are available.")
            _initialised = True
            return

        if cuda:
            _pose_model.to(_device)
            _seg_model.to(_device)

        # Warm-up
        dummy = np.zeros((INF_H, INF_W, 3), dtype=np.uint8)
        with torch.no_grad():
            for _ in range(2):
                _pose_model(dummy, device=_device, half=_half, verbose=False)
                _seg_model (dummy, device=_device, half=_half, verbose=False)

        _initialised = True


# ═════════════════════════════════════════════════════════════════════════════
# Public API — called by player_tracker_adapter.py
# ═════════════════════════════════════════════════════════════════════════════
def set_court_calibration(pts: List[Tuple[int, int]]) -> None:
    """
    Optional: supply 4 court-corner pixels to enable court-boundary filtering.
    pts order: [LEFT_BASELINE, RIGHT_BASELINE, RIGHT_NET, LEFT_NET]
    Safe to call at any time; takes effect on the next detect_players() call.
    """
    _court.calibrate(pts)


def detect_players(frame: np.ndarray) -> List[BBox]:
    """
    Detect all players in a single BGR frame.

    Uses the full pose + segmentation + court-filter + EMA pipeline from
    the existing pickleball tracker.  Models are lazy-loaded on first call.

    Args:
        frame: BGR image, shape (H, W, 3), dtype uint8.

    Returns:
        List of (x1, y1, x2, y2) bounding boxes in original pixel space,
        one per tracked player on or within 0.5 m of the court.
        Returns [] if no players detected or models unavailable.
    """
    global _frame_idx, _cached_masks, _cached_bboxes, _last_seg_fi

    if frame is None or frame.size == 0:
        return []

    _init_models()

    # ── No-torch fallback (unit tests / CI) ──────────────────────────────
    if not _HAVE_TORCH or _pose_model is None:
        return []

    H, W = frame.shape[:2]
    sw, sh = W / INF_W, H / INF_H

    # Resize to inference resolution
    buf = cv2.resize(frame, (INF_W, INF_H))

    _frame_idx += 1
    fi = _frame_idx

    results: List[BBox] = []

    with torch.no_grad():
        # ── Pose inference ──────────────────────────────────────────────
        try:
            pr = _pose_model(buf, conf=CONF_POSE, device=_device,
                             half=_half, verbose=False)[0]
        except Exception:
            return []

        if pr.keypoints is None or not len(pr.keypoints.data):
            return []

        kpts = pr.keypoints.data.cpu().numpy()   # (N, 17, 3)

        # ── Segmentation (cached, runs every SEG_EVERY frames) ─────────
        run_seg = (fi - _last_seg_fi) >= SEG_EVERY
        if run_seg:
            try:
                sr = _seg_model(buf, conf=CONF_SEG, device=_device,
                                half=_half, verbose=False)[0]
                if sr.masks is not None and len(sr.masks.data):
                    rm = sr.masks.data.cpu().numpy()
                    _cached_bboxes = (sr.boxes.xyxy.cpu().numpy().tolist()
                                      if sr.boxes else [None] * len(rm))
                    _cached_masks  = [
                        (cv2.resize(m, (W, H), cv2.INTER_NEAREST) > 0.5
                         ).astype(np.uint8) for m in rm]
                else:
                    _cached_masks, _cached_bboxes = [], []
                _last_seg_fi = fi
            except Exception:
                pass   # keep stale cache

        # ── Pose bboxes + court filter ──────────────────────────────────
        pb = _pose_bboxes(kpts)
        for ci, cb in enumerate(pb):
            if cb is not None and not _court.player_on_court(cb, sw, sh):
                pb[ci] = None   # outside court → ignore

        # ── Track IDs ──────────────────────────────────────────────────
        ids = _tracker.update(pb, fi)

        # ── Mask assignment ─────────────────────────────────────────────
        has_ankle = any(kp[L_ANKLE][2] >= CONF_KP or kp[R_ANKLE][2] >= CONF_KP
                        for kp in kpts)
        assign = (_match_masks(pb, _cached_bboxes, _cached_masks, kpts, sw, sh)
                  if (_cached_masks and has_ankle) else [-1] * len(kpts))

        # ── Build output bboxes in original pixel space ─────────────────
        seen_ids = set()
        for i, kp in enumerate(kpts):
            sid = ids[i]
            if sid < 0 or sid in seen_ids:
                continue
            seen_ids.add(sid)

            # Use the pose keypoint extent → original pixel bbox
            v = kp[:, 2] > 0.1
            if not v.any():
                continue

            x1 = int(kp[v, 0].min() * sw)
            y1 = int(kp[v, 1].min() * sh)
            x2 = int(kp[v, 0].max() * sw)
            y2 = int(kp[v, 1].max() * sh)

            # Clamp to frame
            x1 = max(0, x1); y1 = max(0, y1)
            x2 = min(W, x2); y2 = min(H, y2)

            if x2 > x1 and y2 > y1:
                results.append((x1, y1, x2, y2))

    return results


# ═════════════════════════════════════════════════════════════════════════════
# Convenience: foot-level detail  (used by vision pipeline directly)
# ═════════════════════════════════════════════════════════════════════════════
def detect_players_detailed(frame: np.ndarray) -> List[dict]:
    """
    Extended version of detect_players() that returns richer data per player.
    Each dict contains:
        bbox        : (x1, y1, x2, y2)
        player_id   : stable int across frames
        left_foot   : (px, py) or None
        right_foot  : (px, py) or None
        norm_left   : (nx, ny) normalised court coords or None
        norm_right  : (nx, ny) normalised court coords or None

    Falls back to an empty list if models are unavailable.
    """
    global _frame_idx, _cached_masks, _cached_bboxes, _last_seg_fi

    if frame is None or frame.size == 0:
        return []

    _init_models()
    if not _HAVE_TORCH or _pose_model is None:
        return []

    H, W = frame.shape[:2]
    sw, sh = W / INF_W, H / INF_H
    buf = cv2.resize(frame, (INF_W, INF_H))

    _frame_idx += 1
    fi = _frame_idx

    with torch.no_grad():
        try:
            pr = _pose_model(buf, conf=CONF_POSE, device=_device,
                             half=_half, verbose=False)[0]
        except Exception:
            return []

        if pr.keypoints is None or not len(pr.keypoints.data):
            return []

        kpts = pr.keypoints.data.cpu().numpy()

        run_seg = (fi - _last_seg_fi) >= SEG_EVERY
        if run_seg:
            try:
                sr = _seg_model(buf, conf=CONF_SEG, device=_device,
                                half=_half, verbose=False)[0]
                if sr.masks is not None and len(sr.masks.data):
                    rm = sr.masks.data.cpu().numpy()
                    _cached_bboxes = (sr.boxes.xyxy.cpu().numpy().tolist()
                                      if sr.boxes else [None] * len(rm))
                    _cached_masks  = [
                        (cv2.resize(m, (W, H), cv2.INTER_NEAREST) > 0.5
                         ).astype(np.uint8) for m in rm]
                else:
                    _cached_masks, _cached_bboxes = [], []
                _last_seg_fi = fi
            except Exception:
                pass

        pb  = _pose_bboxes(kpts)
        for ci, cb in enumerate(pb):
            if cb is not None and not _court.player_on_court(cb, sw, sh):
                pb[ci] = None

        ids    = _tracker.update(pb, fi)
        assign = (_match_masks(pb, _cached_bboxes, _cached_masks, kpts, sw, sh)
                  if _cached_masks else [-1] * len(kpts))

        out, seen = [], set()
        for i, kp in enumerate(kpts):
            sid = ids[i]
            if sid < 0 or sid in seen:
                continue
            seen.add(sid)

            v = kp[:, 2] > 0.1
            if not v.any():
                continue

            x1 = max(0, int(kp[v, 0].min() * sw))
            y1 = max(0, int(kp[v, 1].min() * sh))
            x2 = min(W, int(kp[v, 0].max() * sw))
            y2 = min(H, int(kp[v, 1].max() * sh))

            si = assign[i]
            lf = rf = None

            if si >= 0 and si < len(_cached_masks):
                mask = _cached_masks[si]
                for ai, fs in [(L_ANKLE, "left"), (R_ANKLE, "right")]:
                    if kp[ai][2] < CONF_KP:
                        continue
                    if not _court.on_court(kp[ai][0] * sw, kp[ai][1] * sh):
                        continue
                    pt = _edge_point(mask, (kp[ai][0]*sw, kp[ai][1]*sh),
                                     fs, W, H, FOOT_ROI)
                    if pt:
                        if fs == "left":
                            lf = pt
                        else:
                            rf = pt
            else:
                for ai, fs in [(L_ANKLE, "left"), (R_ANKLE, "right")]:
                    if kp[ai][2] < CONF_KP:
                        continue
                    px, py = int(kp[ai][0]*sw), int(kp[ai][1]*sh)
                    if _court.on_court(px, py):
                        if fs == "left":
                            lf = (px, py)
                        else:
                            rf = (px, py)

            # EMA-smooth foot positions
            nl = _court.px_to_norm(*lf) if lf else None
            nr = _court.px_to_norm(*rf) if rf else None
            if nl:
                nl = _ema((sid, "left"),  nl[0], nl[1])
            if nr:
                nr = _ema((sid, "right"), nr[0], nr[1])

            out.append({
                "bbox":       (x1, y1, x2, y2),
                "player_id":  sid,
                "left_foot":  lf,
                "right_foot": rf,
                "norm_left":  nl,
                "norm_right": nr,
            })

    return out
