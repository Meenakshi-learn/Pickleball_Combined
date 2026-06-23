"""
existing/court_tracking.py — Court Line Detection (User's Existing Code)

RUNS ON: A + B

STUB. Replace with your actual court line detection code.
court_calibrator.py calls detect_lines() during calibration.

DATA FLOW:
  GETS DATA FROM:
    - court_calibrator.py passes a raw BGR frame

  SENDS DATA TO:
    - court_calibrator.py receives a list of line segment tuples
"""

import numpy as np


def detect_lines(frame: np.ndarray) -> list:
    """
    Detect court lines in a single frame.

    Args:
        frame: BGR image as numpy array, shape (height, width, 3), dtype uint8.

    Returns:
        List of line segments. Each line is a tuple: ((x1,y1), (x2,y2))
        where points are in pixel coordinates. Lines represent detected
        court boundaries: baselines, sidelines, centerline, NVZ lines.
        Returns empty list if no lines detected.

    REPLACE THIS WITH YOUR ACTUAL COURT LINE DETECTION CODE.
    """
    raise NotImplementedError("Replace with your actual court line detection code")
