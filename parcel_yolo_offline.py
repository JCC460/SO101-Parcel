"""Compatibility adapter for Ultralytics axis-aligned parcel detections."""
class ParcelDetector:
    def __init__(self, weights, class_names=('parcel',), conf=0.25, device='cpu'):
        from ultralytics import YOLO
        if not weights.is_file():
            raise FileNotFoundError(f'Provide your own parcel detector weights at {weights}')
        self.model = YOLO(str(weights))
        self.names = set(class_names)
        self.conf = conf
        self.device = device

    def detect(self, frame):
        result = self.model.predict(frame, device=self.device, conf=self.conf, verbose=False)[0]
        detections = []
        if result.boxes is None:
            raise ValueError('Expected a bounding-box detection model.')
        for box in result.boxes:
            if result.names[int(box.cls.item())] not in self.names:
                continue
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append(dict(confidence=float(box.conf.item()),
                xyxy_px=[x1, y1, x2, y2], center_px=[(x1+x2)/2, (y1+y2)/2],
                corners_px=[[x1,y1],[x2,y1],[x2,y2],[x1,y2]]))
        return {'detections': detections}
