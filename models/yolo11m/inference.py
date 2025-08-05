
from ultralytics import YOLO

model = YOLO("yolo11m.pt") if __name__.find("yolo11x") != -1 else YOLO("yolo11m.pt")

def infer(source):
    return model(source)

def format_predictions(results, img_id):
    preds = []
    res = results[0]  # при batch===1
    boxes = res.boxes.xyxy.cpu().numpy()
    scores = res.boxes.conf.cpu().numpy()
    classes = res.boxes.cls.cpu().numpy().astype(int)

    for (x1, y1, x2, y2), conf, cls in zip(boxes, scores, classes):
        if cls != 0:  # YOLO class 0 = person
            continue
        preds.append({
            "image_id": img_id,
            "category_id": 1,  # COCO class_id for person is 1
            "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
            "score": float(conf)
        })
    return preds
