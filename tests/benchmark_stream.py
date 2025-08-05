import cv2
import torch
from pathlib import Path
from models.yolo11x.inference import infer as infer_x, format_predictions as fmt_x
from models.yolo11m.inference import infer as infer_m, format_predictions as fmt_m

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def draw_boxes(frame, results, model_name):
    res = results[0]
    boxes = res.boxes.xyxy.cpu().numpy()
    scores = res.boxes.conf.cpu().numpy()
    classes = res.boxes.cls.cpu().numpy().astype(int)
    for (x1, y1, x2, y2), score, cls in zip(boxes, scores, classes):
        if cls != 0:  # Только 'person'
            continue
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        label = f"{model_name}: {score:.2f}"
        cv2.putText(frame, label, (int(x1), int(y1) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    return frame

def run_inference(video_path, model_name="yolo11x", save_path="output.avi"):
    from models.yolo11x.inference import infer as infer_x, format_predictions as fmt_x
    from models.yolo11m.inference import infer as infer_m, format_predictions as fmt_m

    if model_name == "yolo11x":
        infer_fn, fmt_fn = infer_x, fmt_x
    elif model_name == "yolo11m":
        infer_fn, fmt_fn = infer_m, fmt_m
    else:
        raise ValueError("Unknown model")

    cap = cv2.VideoCapture(str(video_path))
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(save_path, fourcc, 25.0, (640, 640))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Resize frame to 640x640 (required by YOLO)
        resized = cv2.resize(frame, (640, 640))
        results = infer_fn(resized)

        for res in results:
            boxes = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            classes = res.boxes.cls.cpu().numpy().astype(int)

            for (x1, y1, x2, y2), conf, cls in zip(boxes, confs, classes):
                if cls != 0:  # Только класс 'person'
                    continue
                cv2.rectangle(resized, (int(x1), int(y1)), (int(x2), int(y2)), (0,255,0), 2)
                cv2.putText(resized, f"person {conf:.2f}", (int(x1), int(y1)-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

        out.write(cv2.cvtColor(resized, cv2.COLOR_RGB2BGR))
        #cv2.imshow('YOLO inference', resized)
        #if cv2.waitKey(1) & 0xFF == ord('q'):
        #    break

    cap.release()
    out.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_inference(video_path=Path("test.mp4"), model_name="yolo11x", save_path="output_yolo11x.avi")
    run_inference(video_path=Path("test.mp4"), model_name="yolo11m", save_path="output_yolo11m.avi")