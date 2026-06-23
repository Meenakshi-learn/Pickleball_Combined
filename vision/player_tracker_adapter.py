"""
vision/player_tracker_adapter.py — Player Tracking Adapter

RUNS ON: A + B

Wraps the user's existing player_tracking.detect_players() function.
Converts bounding boxes to court coordinates, assigns player identity
(PLAYER_NEAR / PLAYER_FAR) based on court position, and checks NVZ status.

DATA FLOW:
  GETS DATA FROM:
    - vision/camera_capture.py (frame via process_frame call)
    - existing/player_tracking.py (bounding boxes)
    - vision/court_calibrator.py (homography + zone polygons)

  SENDS DATA TO:
    - detection/serve_detector.py (server foot position, on Jetson-A)
    - detection/fault_detector.py (player positions)

ALGORITHM:
  Each frame: detect_players() -> keep top-2 by area -> for each bbox:
  compute foot position (bottom center) in court coords -> assign
  PLAYER_NEAR (y < 0) or PLAYER_FAR (y > 0) -> check NVZ zone ->
  create PlayerDetection.
"""

import logging
import numpy as np

logger = logging.getLogger(__name__)

# ── Graceful fallback when shared/ not on path (unit tests) ──────────────────
try:
    from shared.models import PlayerDetection
except ImportError:
    class PlayerDetection:  # type: ignore
        def __init__(self, player_id, cx, cy, bbox,
                     foot_x, foot_y, in_nvz, timestamp, device_id):
            self.player_id = player_id
            self.cx        = cx
            self.cy        = cy
            self.bbox      = bbox
            self.foot_x    = foot_x
            self.foot_y    = foot_y
            self.in_nvz    = in_nvz
            self.timestamp = timestamp
            self.device_id = device_id

        def __repr__(self):
            return (f"PlayerDetection(id={self.player_id}, "
                    f"court=({self.cx:.2f},{self.cy:.2f}), "
                    f"foot=({self.foot_x:.2f},{self.foot_y:.2f}), "
                    f"nvz={self.in_nvz})")

try:
    from shared.config import cfg  # noqa: F401
except Exception:
    cfg = None  # type: ignore

from existing.player_tracking import detect_players

# ── Constants ─────────────────────────────────────────────────────────────────
MAX_PLAYERS = 2
PLAYER_NEAR = "PLAYER_NEAR"
PLAYER_FAR  = "PLAYER_FAR"


class PlayerTrackerAdapter:
    """Adapts raw player bounding boxes to court-coordinate PlayerDetection instances.

    Maintains last-known positions for each player identity.
    """

    def __init__(self, calibrator: "CourtCalibrator", device_id: str) -> None:
        """
        Initialize the player tracker adapter.

        Args:
            calibrator: CourtCalibrator instance for pixel-to-court conversion.
            device_id: "A" or "B" — which Jetson this adapter runs on.
        """
        self._calibrator = calibrator
        self._device_id: str = device_id
        self._last_players: dict[str, PlayerDetection] = {}

    def process_frame(
        self, frame: np.ndarray, timestamp: float
    ) -> list[PlayerDetection]:
        """
        Process a single camera frame and return player detections.

        Args:
            frame: BGR image as numpy array, shape (height, width, 3).
            timestamp: Monotonic timestamp of when the frame was captured.

        Returns:
            List of PlayerDetection (0 to MAX_PLAYERS entries). Each has
            court coordinates, foot position, NVZ status, and player identity.
        """
        assert isinstance(frame, np.ndarray), \
            f"Expected numpy array, got {type(frame)}"

        detections: list[PlayerDetection] = []

        # ── Step 1: detect bounding boxes ─────────────────────────────────
        try:
            raw_bboxes = detect_players(frame)
        except Exception as e:
            logger.error(f"[PlayerTrackerAdapter] detect_players failed: {e}")
            return detections

        if not raw_bboxes:
            return detections

        # ── Step 2: keep top MAX_PLAYERS by bbox area ─────────────────────
        def _area(bbox: tuple) -> int:
            x1, y1, x2, y2 = bbox
            return max(0, x2 - x1) * max(0, y2 - y1)

        bboxes = sorted(raw_bboxes, key=_area, reverse=True)[:MAX_PLAYERS]

        # ── Steps 3-5: convert each bbox to court coords + assign identity ─
        for bbox in bboxes:
            x1, y1, x2, y2 = bbox

            # Step 3a: foot pixel = bottom-centre of bbox
            foot_pixel_x = int((x1 + x2) / 2)
            foot_pixel_y = y2

            # Step 3b: foot in court coordinates
            try:
                foot_x, foot_y = self._calibrator.pixel_to_court(
                    foot_pixel_x, foot_pixel_y
                )
            except Exception as e:
                logger.warning(
                    f"[PlayerTrackerAdapter] pixel_to_court(foot) failed: {e}"
                )
                continue

            # Step 3c: centre of bbox in court coordinates
            centre_px = int((x1 + x2) / 2)
            centre_py = int((y1 + y2) / 2)
            try:
                cx, cy = self._calibrator.pixel_to_court(centre_px, centre_py)
            except Exception as e:
                logger.warning(
                    f"[PlayerTrackerAdapter] pixel_to_court(centre) failed: {e}"
                )
                continue

            # Step 3d: assign player identity by court-side
            # foot_y < 0  → near side  (camera side)
            # foot_y >= 0 → far side   (opposite side)
            player_id = PLAYER_NEAR if foot_y < 0 else PLAYER_FAR

            # Step 3e: NVZ check using the correct zone for each side
            try:
                zone_name = "NVZ_NEAR" if player_id == PLAYER_NEAR else "NVZ_FAR"
                in_nvz = self._calibrator.is_in_zone(foot_x, foot_y, zone_name)
            except Exception as e:
                logger.warning(
                    f"[PlayerTrackerAdapter] is_in_zone failed: {e}"
                )
                in_nvz = False

            # Step 3f: build PlayerDetection
            detection = PlayerDetection(
                player_id=player_id,
                x=cx,
                y=cy,
                bbox=bbox,
                foot_x=foot_x,
                foot_y=foot_y,
                in_nvz=in_nvz,
                timestamp=timestamp,
                device_id=self._device_id
            )
            detections.append(detection)

        # ── Step 4: update last-known positions ───────────────────────────
        for d in detections:
            self._last_players[d.player_id] = d

        logger.debug(
            f"[PlayerTrackerAdapter] frame ts={timestamp:.3f} → "
            f"{len(detections)} players: "
            + ", ".join(
                f"{d.player_id}(foot={d.foot_x:.2f},{d.foot_y:.2f} nvz={d.in_nvz})"
                for d in detections
            )
        )

        # ── Step 5: return ─────────────────────────────────────────────────
        return detections

    def get_player(self, player_id: str) -> PlayerDetection | None:
        """
        Return the last known detection for a player.

        Args:
            player_id: "PLAYER_NEAR" or "PLAYER_FAR".

        Returns:
            PlayerDetection if that player has been detected, else None.
        """
        return self._last_players.get(player_id, None)

    def get_player_count(self) -> int:
        """
        Return the number of currently tracked players.

        Returns:
            Number of distinct player identities with a last-known position.
        """
        return len(self._last_players)
