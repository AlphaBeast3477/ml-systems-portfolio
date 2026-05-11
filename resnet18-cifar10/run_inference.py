import pycuda.autoinit
import pycuda.driver as cuda
import tensorrt as trt
import numpy as np
import pickle
import os

def load_test_image(data_dir):
    path = os.path.join(data_dir, "test_batch")
    with open(path, 'rb') as f:
        batch = pickle.load(f, encoding='bytes')
    image = batch[b'data'][0].reshape(3, 32, 32).astype(np.float32) / 255.0
    mean = np.array([0.4914, 0.4822, 0.4465]).reshape(3,1,1)
    std  = np.array([0.2470, 0.2435, 0.2616]).reshape(3,1,1)
    image = (image - mean) / std
    return np.ascontiguousarray(image[np.newaxis], dtype=np.float32)

def run_inference():
    logger = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(logger)

    with open("/workspace/resnet18_int8.trt", "rb") as f:
        engine = runtime.deserialize_cuda_engine(f.read())

    context = engine.create_execution_context()

    # Allocate buffers
    input_mem  = cuda.mem_alloc(1 * 3 * 32 * 32 * 4)
    output_mem = cuda.mem_alloc(1 * 10 * 4)
    stream     = cuda.Stream()

    # Load image
    image = load_test_image("/workspace/data/cifar-10-batches-py")

    # Time the inference
    import time
    cuda.memcpy_htod_async(input_mem, image, stream)
    stream.synchronize()

    start = time.perf_counter()
    context.execute_async_v2(
        bindings=[int(input_mem), int(output_mem)],
        stream_handle=stream.handle
    )
    stream.synchronize()
    end = time.perf_counter()

    # Get output
    output = np.empty(10, dtype=np.float32)
    cuda.memcpy_dtoh_async(output, output_mem, stream)
    stream.synchronize()

    classes = ['plane','car','bird','cat','deer',
               'dog','frog','horse','ship','truck']
    predicted = np.argmax(output)

    print(f"Raw Logits: {output}")
    print(f"Top Prediction: {classes[predicted]} (Index: {predicted})")
    print(f"Latency: {(end - start) * 1000:.3f} ms")

if __name__ == "__main__":
    run_inference()
