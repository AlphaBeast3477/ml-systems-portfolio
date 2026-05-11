import tensorrt as trt
import numpy as np
import pickle
import pycuda.autoinit
import pycuda.driver as cuda
import os

# --- CIFAR-10 Calibrator ---
class CIFAR10Calibrator(trt.IInt8MinMaxCalibrator):
    def __init__(self, data_dir, batch_size=64, num_batches=10):
        super().__init__()
        self.batch_size = batch_size
        self.num_batches = num_batches
        self.current_batch = 0
        self.data = self._load_cifar10(data_dir)
        self.cache_file = "/workspace/calibration.cache"
        self.device_input = cuda.mem_alloc(
            batch_size * 3 * 32 * 32 * 4
        )

    def _load_cifar10(self, data_dir):
        batches = []
        for i in range(1, 6):
            path = os.path.join(data_dir, f"data_batch_{i}")
            with open(path, 'rb') as f:
                batch = pickle.load(f, encoding='bytes')
                images = batch[b'data'].reshape(-1, 3, 32, 32)
                images = images.astype(np.float32) / 255.0
                mean = np.array([0.4914, 0.4822, 0.4465]).reshape(1,3,1,1)
                std  = np.array([0.2470, 0.2435, 0.2616]).reshape(1,3,1,1)
                images = (images - mean) / std
                batches.append(images)
        return np.concatenate(batches, axis=0)

    def get_batch_size(self):
        return self.batch_size

    def get_batch(self, names):
        if self.current_batch >= self.num_batches:
            return None
        start = self.current_batch * self.batch_size
        batch = self.data[start:start + self.batch_size]
        batch = np.ascontiguousarray(batch, dtype=np.float32)
        assert batch.nbytes -- self.batch_size * 3 *32 * 32 *4, \
        	f"Size mismatch: {batch.nbytes}"
        cuda.memcpy_htod(self.device_input, batch)
        self.current_batch += 1
        print(f"Calibration batch {self.current_batch}/{self.num_batches}")
        return [int(self.device_input)]

    def read_calibration_cache(self):
        if os.path.exists(self.cache_file):
            with open(self.cache_file, 'rb') as f:
                return f.read()
        return None

    def write_calibration_cache(self, cache):
        with open(self.cache_file, 'wb') as f:
            f.write(cache)

# --- Build Engine ---
def build_engine():
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, logger)

    with open("/workspace/resnet18_quantized.onnx", "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(parser.get_error(i))
            return None

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    config.set_flag(trt.BuilderFlag.INT8)

    calibrator = CIFAR10Calibrator(
        data_dir="/workspace/data/cifar-10-batches-py",
        batch_size=64,
        num_batches=10
    )
    config.int8_calibrator = calibrator

    print("Building INT8 engine — this will take a few minutes...")
    serialized = builder.build_serialized_network(network, config)

    with open("/workspace/resnet18_int8.trt", "wb") as f:
        f.write(serialized)
    print("Engine saved to /workspace/resnet18_int8.trt")

if __name__ == "__main__":
    build_engine()
