import time
import torch
import psutil
import cv2
import numpy as np
from pathlib import Path
from torchvision.transforms import ToTensor
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import pandas as pd

from models.yolo11x.inference import infer as infer_x, format_predictions as fmt_x
from models.yolo11m.inference import infer as infer_m, format_predictions as fmt_m

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_image(img_path):
    img = cv2.imread(str(img_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_tensor = ToTensor()(img).unsqueeze(0).to(device)  # BCHW
    return img_tensor

def benchmark_model(infer_fn, fmt_fn, images_dir, ann_file, num=200):
    coco = COCO(str(ann_file))
    img_ids = coco.getImgIds()[:num]
    timings, mem_deltas = [], []
    preds = []

    for img_id in img_ids:
        img_info = coco.loadImgs(img_id)[0]
        img_path = images_dir / img_info['file_name']
        img = load_image(img_path)

        if device.type == "cuda":
            torch.cuda.empty_cache()
        start_mem = psutil.Process().memory_info().rss

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()

        results = infer_fn(img)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.time()

        end_mem = psutil.Process().memory_info().rss
        mem_deltas.append((end_mem - start_mem) / 1e6)
        timings.append((t1 - t0) * 1000)

        preds.extend(fmt_fn(results, img_id))

    coco_dt = coco.loadRes(preds)
    evaluator = COCOeval(coco, coco_dt, iouType='bbox')
    evaluator.params.imgIds = img_ids
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    stats = {
        'image_fps': 1000 / np.mean(timings),
        'cpu_mem_delta_mb': np.max(mem_deltas),
        'mAP@0.5': evaluator.stats[1],
        'mAP@0.75': evaluator.stats[2],
        'AP(avg)': evaluator.stats[0]
    }
    return stats


def main():
    dataset_dir = Path('../data/test')
    ann_file = dataset_dir / '_annotations.coco.json'
    images_dir = dataset_dir

    rows = []
    for name, (infer_fn, fmt_fn) in [
        ('yolo11x', (infer_x, fmt_x)),
        ('yolo11m', (infer_m, fmt_m)),
    ]:
        print(f'🔍 Benchmarking {name}...')
        stats = benchmark_model(infer_fn, fmt_fn, images_dir, ann_file, num=200)
        rows.append({'model': name, **stats})

    df = pd.DataFrame(rows)
    df.to_csv('../results/results_images.csv', index=False)
    print(df)


if __name__ == '__main__':
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    main()
