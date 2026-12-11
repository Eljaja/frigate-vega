"""Compare Frigate CPU and Vega detectors on an N x 320 x 320 x 3 uint8 .npy corpus."""
import argparse
import time

import numpy as np
from frigate.detectors import create_detector
from frigate.detectors.detector_config import ModelConfig
from frigate.detectors.plugins.cpu_tfl import CpuDetectorConfig
from frigate.detectors.plugins.vega_ncnn import VegaDetectorConfig


def run(detector, images, rounds):
    detector.detect_raw(images[:1])
    results, times = [], []
    for i in range(rounds * len(images)):
        idx = i % len(images)
        start = time.perf_counter()
        rows = detector.detect_raw(images[idx:idx + 1])
        times.append(1000 * (time.perf_counter() - start))
        if i < len(images):
            results.append(rows[rows[:, 1] >= 0.4])
    return results, np.percentile(times, [50, 95]).round(2)


def overlap(a, b):
    size = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    intersection = np.prod(size)
    union = np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - intersection
    return intersection / union if union > 0 else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('images')
    parser.add_argument('--rounds', type=int, default=5)
    args = parser.parse_args()
    images = np.load(args.images, allow_pickle=False)
    if images.dtype != np.uint8 or images.shape[1:] != (320, 320, 3) or not len(images):
        raise ValueError('expected nonempty RGB uint8 corpus, N x 320 x 320 x 3')
    model = ModelConfig(path='/cpu_model.tflite', width=320, height=320)
    reference, cpu = run(create_detector(CpuDetectorConfig(type='cpu', model=model)), images, args.rounds)
    actual, gpu = run(create_detector(VegaDetectorConfig(type='vega_ncnn', model=model)), images, args.rounds)
    scores, ious = [], []
    for ref, out in zip(reference, actual):
        available = set(range(len(out)))
        for row in sorted(ref, key=lambda x: -x[1]):
            candidates = [(overlap(row[2:], out[j, 2:]), j) for j in available if row[0] == out[j, 0]]
            if candidates:
                iou, j = max(candidates)
                if iou >= .5:
                    available.remove(j)
                    scores.append(abs(row[1] - out[j, 1]))
                    ious.append(iou)
    print('frames', len(images), 'rounds', args.rounds, 'CPU p50/p95 ms', cpu, 'Vulkan p50/p95 ms', gpu)
    print('CPU detections', sum(map(len, reference)), 'Vulkan detections', sum(map(len, actual)), 'matched', len(ious))
    if scores:
        print('min IoU', min(ious), 'max absolute score change', max(scores))


if __name__ == '__main__':
    main()
