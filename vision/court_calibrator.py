import cv2
import numpy as np


class CourtModel:
    def __init__(self, homography, width=20, length=44):
        self.homography = homography
        self.width = width
        self.length = length

class CourtCalibrator:

    def __init__(self):
        self._court_model = None
        self._calibration_valid = False

    # ─────────────────────────────────────────
    # MANUAL CALIBRATION
    # ─────────────────────────────────────────
    def calibrate_manual(self, pixel_points):
        """
        pixel_points must be:
        [BL, BR, TR, TL]
        """

        court_points = np.array([
            [-10, -22],
            [10, -22],
            [10, 22],
            [-10, 22]
        ], dtype=np.float32)

        H, _ = cv2.findHomography(pixel_points, court_points)

        self._court_model = CourtModel(H)
        self._calibration_valid = True

        return self._court_model

    # ─────────────────────────────────────────
    # PIXEL → COURT
    # ─────────────────────────────────────────
    def pixel_to_court(self, px, py):
        if self._court_model is None:
            return 0.0, 0.0

        pts = np.array([[[px, py]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(pts, self._court_model.homography)

        return float(transformed[0][0][0]), float(transformed[0][0][1])

    # ─────────────────────────────────────────
    # COURT → PIXEL (FOR DRAWING)
    # ─────────────────────────────────────────
    def court_to_pixel(self, cx, cy):
        if self._court_model is None:
            return (0, 0)

        H_inv = np.linalg.inv(self._court_model.homography)

        pts = np.array([[[cx, cy]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(pts, H_inv)

        return int(transformed[0][0][0]), int(transformed[0][0][1])

    # ─────────────────────────────────────────
    def is_calibration_valid(self):
        return self._calibration_valid

    def get_court_model(self):
        return self._court_model
    def is_in_zone(self, x, y, zone_name=None):
        return False
