import os
import cv2
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

ENGINE_PATH = os.path.join(
    BASE_DIR,
    "models",
    "wasb_tennis.engine"
)

INPUT_H = 288
INPUT_W = 512

SCORE_THRESHOLD = 0.50
FINAL_SCORE_THRESHOLD = 0.60

MAX_JUMP = 120
TOP_REJECT_RATIO = 0.15


class WASBDetector:

    def __init__(self, engine_path=ENGINE_PATH):

        logger = trt.Logger(trt.Logger.WARNING)

        with open(engine_path, "rb") as f:
            runtime = trt.Runtime(logger)
            self.engine = runtime.deserialize_cuda_engine(
                f.read()
            )

        self.context = self.engine.create_execution_context()

        self.input_name = self.engine.get_tensor_name(0)
        self.output_name = self.engine.get_tensor_name(1)

        self.input_shape = tuple(
            self.engine.get_tensor_shape(
                self.input_name
            )
        )

        self.output_shape = tuple(
            self.engine.get_tensor_shape(
                self.output_name
            )
        )

        self.h_output = np.empty(
            self.output_shape,
            dtype=np.float32
        )

        self.d_input = cuda.mem_alloc(
            int(
                np.prod(self.input_shape)
                * np.float32().nbytes
            )
        )

        self.d_output = cuda.mem_alloc(
            int(
                np.prod(self.output_shape)
                * np.float32().nbytes
            )
        )

        self.stream = cuda.Stream()

        self.frame_buffer = []

        self.prev_point = None

        self.last_output = None

        print("WASB V3 Loaded")

    def _sigmoid(self, x):

        return 1.0 / (
            1.0 + np.exp(-x)
        )

    def _preprocess(self, frame):

        frame = cv2.resize(
            frame,
            (INPUT_W, INPUT_H)
        )

        frame = (
            frame.astype(np.float32)
            / 255.0
        )

        return frame

    def _blob_center(self, hm):

        if np.max(hm) < SCORE_THRESHOLD:
            return None

        _, mask = cv2.threshold(
            hm,
            SCORE_THRESHOLD,
            1,
            cv2.THRESH_BINARY
        )

        mask = mask.astype(np.uint8)

        num_labels, labels = cv2.connectedComponents(
            mask
        )

        candidates = []

        for label in range(1, num_labels):

            ys, xs = np.where(
                labels == label
            )

            if len(xs) == 0:
                continue

            area = len(xs)

            # reject tiny noise

            if area < 2:
                continue

            # reject large blobs
            # shoes, walls, court lines

            if area > 40:
                continue

            w = xs.max() - xs.min() + 1
            h = ys.max() - ys.min() + 1

            ratio = w / float(h)

            # reject elongated shapes

            if ratio < 0.5:
                continue

            if ratio > 2.0:
                continue

            weights = hm[ys, xs]

            score = float(
                np.max(weights)
            )

            x = float(
                np.sum(xs * weights)
                / np.sum(weights)
            )

            y = float(
                np.sum(ys * weights)
                / np.sum(weights)
            )

            candidates.append(
                (x, y, score)
            )

        return candidates

    def infer(self, frame):

        frame_h, frame_w = frame.shape[:2]

        frame = self._preprocess(frame)

        self.frame_buffer.append(frame)

        if len(self.frame_buffer) < 3:
            return None

        if len(self.frame_buffer) > 3:
            self.frame_buffer.pop(0)

        stacked = np.concatenate(
            self.frame_buffer,
            axis=2
        )

        tensor = np.transpose(
            stacked,
            (2, 0, 1)
        )

        tensor = np.expand_dims(
            tensor,
            axis=0
        )

        tensor = np.ascontiguousarray(
            tensor,
            dtype=np.float32
        )

        cuda.memcpy_htod_async(
            self.d_input,
            tensor,
            self.stream
        )

        self.context.set_tensor_address(
            self.input_name,
            int(self.d_input)
        )

        self.context.set_tensor_address(
            self.output_name,
            int(self.d_output)
        )

        self.context.execute_async_v3(
            stream_handle=self.stream.handle
        )

        cuda.memcpy_dtoh_async(
            self.h_output,
            self.d_output,
            self.stream
        )

        self.stream.synchronize()

        output = self._sigmoid(
            self.h_output.copy()
        )

        self.last_output = output

        best = None

        for ch in range(output.shape[1]):

            hm = output[0, ch]

            candidates = self._blob_center(
                hm
            )

            if candidates is None:
                continue

            for x, y, score in candidates:

                if y < INPUT_H * TOP_REJECT_RATIO:
                    continue

                if score < FINAL_SCORE_THRESHOLD:
                    continue

                sx = x * frame_w / INPUT_W
                sy = y * frame_h / INPUT_H

                if self.prev_point is not None:

                    dist = np.hypot(
                        sx - self.prev_point[0],
                        sy - self.prev_point[1]
                    )

                    if dist > MAX_JUMP:
                        continue

                if (
                    best is None
                    or score > best[2]
                ):
                    best = (
                        sx,
                        sy,
                        score
                    )

        if best is not None:

            self.prev_point = (
                best[0],
                best[1]
            )

        return best
