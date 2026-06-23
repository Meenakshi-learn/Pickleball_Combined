import tensorrt as trt
import numpy as np
import pycuda.driver as cuda
import pycuda.autoinit
import cv2


class TensorRTModel:
    def __init__(self, engine_path):

        TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

        # Load engine
        with open(engine_path, "rb") as f, trt.Runtime(TRT_LOGGER) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())

        self.context = self.engine.create_execution_context()

        # Get input/output names (TensorRT 8+)
        self.input_name = self.engine.get_tensor_name(0)
        self.output_name = self.engine.get_tensor_name(1)

        print("✅ TRT Loaded")
        print("Input:", self.input_name)
        print("Output:", self.output_name)

        # Get shapes
        self.input_shape = self.engine.get_tensor_shape(self.input_name)
        self.output_shape = self.engine.get_tensor_shape(self.output_name)

        # Allocate memory
        self.d_input = cuda.mem_alloc(trt.volume(self.input_shape) * np.float32().nbytes)
        self.d_output = cuda.mem_alloc(trt.volume(self.output_shape) * np.float32().nbytes)

    # ─────────────────────────────────────────
    def preprocess(self, frame):

        img = cv2.resize(frame, (640, 640))
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))  # CHW
        img = np.expand_dims(img, axis=0)   # NCHW

        return np.ascontiguousarray(img)

    # ─────────────────────────────────────────
    def infer(self, frame):

        img = self.preprocess(frame)

        # Copy to GPU
        cuda.memcpy_htod(self.d_input, img)

        # Set tensor addresses
        self.context.set_tensor_address(self.input_name, int(self.d_input))
        self.context.set_tensor_address(self.output_name, int(self.d_output))

        # Run inference
        self.context.execute_v2([])

        # Copy output back
        output = np.empty(self.output_shape, dtype=np.float32)
        cuda.memcpy_dtoh(output, self.d_output)

        return output
