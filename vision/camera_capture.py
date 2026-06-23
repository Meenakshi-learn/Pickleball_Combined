import cv2
import time
import queue
import threading
import collections
import numpy as np

from shared.config import cfg

# ── Constants ────────────────────────────────────────────────────────────────

CAMERA_INDEX   = cfg.camera.index
FRAME_WIDTH    = cfg.camera.width
FRAME_HEIGHT   = cfg.camera.height
TARGET_FPS     = cfg.camera.fps
WARMUP_FRAMES  = cfg.camera.warmup_frames
HEALTH_TIMEOUT_SEC = 0.5


def _gstreamer_pipeline(
    sensor_id: int = 0,
    width: int = FRAME_WIDTH,
    height: int = FRAME_HEIGHT,
    fps: int = TARGET_FPS,
) -> str:
    return (
        f"nvarguscamerasrc sensor-id={sensor_id} "
        f"! video/x-raw(memory:NVMM), width={width}, height={height}, "
        f"framerate={fps}/1, format=NV12 "
        f"! nvvidconv "
        f"! video/x-raw, format=BGRx "
        f"! videoconvert "
        f"! video/x-raw, format=BGR "
        f"! appsink drop=1"
    )


class CameraCapture:
    """Threaded camera OR video capture"""

    def __init__(self, video_path: str | None = None) -> None:
        self._cap = None
        self._frame = None
        self._timestamp = 0.0

        self._lock = threading.Lock()
        self._running = False
        self._thread = None

        self._last_frame_time = 0.0
        self._frame_timestamps = collections.deque(maxlen=30)

        self._video_path = video_path
        self._using_video = video_path is not None

        # Output dimensions (frames are normalised to these in _grab_loop)
        self.width = FRAME_WIDTH
        self.height = FRAME_HEIGHT

        # Frames-per-second of the *source*. For a live camera this is the
        # target rate; for a video file it is read from the file so the
        # recorder can be tagged with the correct fps (no fast-forward).
        self.source_fps = float(TARGET_FPS)

        # Video files must NOT drop frames: dropping fast-forwards the output
        # and loses ball positions. A small bounded queue gives lossless,
        # in-order delivery with natural back-pressure (the reader blocks when
        # the consumer is slow instead of overwriting frames). Unused for the
        # live camera, which keeps only the most recent frame.
        self._queue = queue.Queue(maxsize=4)

    # ─────────────────────────────────────────────────────────
    def init_camera(self) -> None:

        # ── VIDEO MODE ─────────────────────────────────────
        if self._using_video:
            print(f"📹 Using video: {self._video_path}")

            cap = cv2.VideoCapture(self._video_path)

            if not cap.isOpened():
                raise RuntimeError(f"❌ Cannot open video: {self._video_path}")

            self._cap = cap

            # Tag the recorder with the true source fps so playback speed and
            # duration match the original (fixes fast-forwarded output).
            src_fps = cap.get(cv2.CAP_PROP_FPS)
            if src_fps and 0 < src_fps < 1000:
                self.source_fps = float(src_fps)
            print(f"   ↳ source fps: {self.source_fps:.3f}")

        # ── CAMERA MODE ────────────────────────────────────
        else:
            print("🎥 Trying Jetson GStreamer pipeline...")

            pipeline = _gstreamer_pipeline(sensor_id=CAMERA_INDEX)
            cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

            if cap.isOpened():
                print("✅ GStreamer camera opened")
                self._cap = cap
            else:
                print("⚠️ Falling back to USB camera")

                cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_V4L2)

                if not cap.isOpened():
                    raise RuntimeError("❌ Cannot open camera")

                cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
                cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

                self._cap = cap

        # ── Warmup (camera only) ───────────────────────────
        if not self._using_video:
            print(f"⏳ Warming up ({WARMUP_FRAMES} frames)")
            for _ in range(WARMUP_FRAMES):
                self._cap.read()

        self._running = True
        self._thread = threading.Thread(target=self._grab_loop, daemon=True)
        self._thread.start()

        print("✅ Capture started")

    # ─────────────────────────────────────────────────────────
    def _grab_loop(self):

        frame_interval = 1.0 / TARGET_FPS

        while self._running:
            start_time = time.monotonic()

            ret, frame = self._cap.read()

            # ── Handle video end / failure ─────────────────
            if not ret:
                if self._using_video:
                    print("🎉 End of video")
                    # Tell the consumer the stream is finished.
                    self._queue.put((None, None))
                    self._running = False
                    break
                else:
                    print("⚠️ Frame grab failed")
                    time.sleep(0.01)
                    continue

            ts = time.monotonic()

            # Resize safety
            if frame.shape[1] != FRAME_WIDTH or frame.shape[0] != FRAME_HEIGHT:
                frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))

            self._frame_timestamps.append(ts)
            self._last_frame_time = ts

            # ── VIDEO: lossless, in-order delivery ─────────
            if self._using_video:
                # Blocks when the consumer is slower, so every frame is kept
                # and processed exactly once → output duration matches input.
                self._queue.put((frame, ts))
                continue

            # ── CAMERA: keep only the most recent frame ────
            with self._lock:
                self._frame = frame
                self._timestamp = ts

            # ── FPS control (camera only) ──────────────────
            elapsed = time.monotonic() - start_time
            sleep_time = frame_interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    # ─────────────────────────────────────────────────────────
    def get_frame(self):
        # ── VIDEO: pull the next frame in order (blocks briefly) ───
        if self._using_video:
            try:
                # (None, None) sentinel is delivered once at end-of-stream.
                return self._queue.get(timeout=5.0)
            except queue.Empty:
                return None, None

        # ── CAMERA: return a copy of the most recent frame ─────────
        with self._lock:
            if self._frame is None:
                return None, None
            return self._frame.copy(), self._timestamp

    # ─────────────────────────────────────────────────────────
    def is_healthy(self):
        if self._last_frame_time == 0:
            return False
        return (time.monotonic() - self._last_frame_time) < HEALTH_TIMEOUT_SEC

    # ─────────────────────────────────────────────────────────
    def get_frame_timestamps(self):
        return list(self._frame_timestamps)

    # ─────────────────────────────────────────────────────────
    def release(self):
        print("🛑 Releasing capture...")
        self._running = False

        # Unblock a video producer that may be parked on a full queue.
        if self._using_video:
            try:
                while True:
                    self._queue.get_nowait()
            except queue.Empty:
                pass

        if self._thread:
            self._thread.join(timeout=2.0)

        if self._cap:
            self._cap.release()

        print("✅ Released")
