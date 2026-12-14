"""Preview parcel and barcode checks for the two ACT handoffs."""

import argparse
import base64
import binascii
import json
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
import zmq

MAX_RESULT_AGE = 0.75
BOX_HOLD_SECONDS = 0.30
PREVIEW_CONFIDENCE = 0.25
HANDOFF_CONFIDENCE = 0.50
ZONE_NEAR_DISTANCE_PX = 24
ZONE_MIN_OVERLAP = 0.25


def parcel_measurement(zone, detection, margin=5):
    corners = np.asarray(detection['corners_px'], dtype=np.float32)
    distances = [cv2.pointPolygonTest(zone, tuple(point), True) for point in corners]
    return min(distances) >= margin, corners


def near_zone(zone, detection):
    center = tuple(detection['center_px'])
    if cv2.pointPolygonTest(zone, center, True) >= -ZONE_NEAR_DISTANCE_PX:
        return True
    corners = np.asarray(detection['corners_px'], dtype=np.float32)
    area = cv2.contourArea(corners)
    overlap, _ = cv2.intersectConvexConvex(zone, corners)
    return area > 0 and overlap >= ZONE_MIN_OVERLAP * area


def is_still(history, tolerance=4):
    return len(history) == history.maxlen and np.ptp(np.stack(history), axis=0).max() <= tolerance


def update_stillness(history, bounds, now, *, missed_only=False):
    if history and now - history[-1][0] > MAX_RESULT_AGE:
        history.clear()
    if bounds is None:
        if not missed_only:
            history.clear()
        return False
    history.append((now, bounds))
    return is_still(deque((box for _, box in history), maxlen=history.maxlen))


def visible_barcodes(frame, detection, decoder):
    x1, y1, x2, y2 = detection['xyxy_px']
    height, width = frame.shape[:2]
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(width, int(np.ceil(x2))), min(height, int(np.ceil(y2)))
    if x2 <= x1 or y2 <= y1:
        return set()
    return {code.text for code in decoder.read_barcodes(frame[y1:y2, x1:x2]) if code.text}


def detect_frame(detector, frame, decoder, zone):
    started = monotonic()
    all_candidates = detector.detect(frame)['detections']
    candidates = [box for box in all_candidates if near_zone(zone, box)]
    detections = [box for box in candidates if box['confidence'] >= HANDOFF_CONFIDENCE]
    codes = visible_barcodes(frame, detections[0], decoder) if decoder and len(detections) == 1 else set()
    return candidates, detections, len(all_candidates) - len(candidates), codes, (monotonic() - started) * 1000


def draw_candidate(canvas, corners, label, color):
    points = np.rint(corners).astype(np.int32)
    cv2.polylines(canvas, [points], True, color, 2)
    x, y = points.min(axis=0)
    origin = (max(0, int(x)), max(61, int(y) - 5))
    cv2.putText(canvas, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(canvas, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-dir', type=Path, default=Path.cwd())
    parser.add_argument('--zone', type=Path, default=Path('act_white_zone.json'))
    parser.add_argument('--barcode', action='store_true', help='Enable barcode verification for ACT 2 to ACT 3')
    parser.add_argument('--expected-code', help='Require this barcode text')
    parser.add_argument('--endpoint', default='tcp://127.0.0.1:5555')
    parser.add_argument('--device', default='cpu', help='Use cpu or GPU index, for example 0')
    args = parser.parse_args()
    decoder = None
    if args.barcode or args.expected_code:
        try:
            import zxingcpp as decoder
        except ImportError:
            parser.error('Barcode verification needs zxing-cpp. Install it with python -m pip install zxing-cpp.')

    sys.path.insert(0, str(args.project_dir.resolve()))
    from parcel_yolo_offline import ParcelDetector

    weights = args.project_dir / 'outputs/parcel-yolo-round3-200/refined/weights/best.pt'
    detector = ParcelDetector(weights, class_names=('parcel',), conf=PREVIEW_CONFIDENCE, device=args.device)
    saved = json.loads(args.zone.read_text()) if args.zone.exists() else None
    zone = np.asarray(saved['corners'], dtype=np.float32) if saved else None
    clicks = []
    history = deque(maxlen=5)
    barcode_history = deque(maxlen=5)
    frame_size = None
    frame = None
    frame_received = 0.0
    frame_number = 0
    submitted_frame = 0
    zone_version = 0
    pending = None
    result_time = 0.0
    result_status = 'DETECTING'
    result_corners = None
    result_color = None
    result_candidates = []
    strong_count = 0
    ignored_count = 0
    last_box = None
    inference_ms = None
    last_status = None
    window = 'ACT handoff vision'
    cv2.namedWindow(window)

    def on_click(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN and zone is None and frame is not None and len(clicks) < 4:
            clicks.append((x, y))

    cv2.setMouseCallback(window, on_click)
    print('Click the four white-zone corners in order, then Enter. R: recalibrate. Q: quit.', flush=True)
    try:
        with ThreadPoolExecutor(max_workers=1) as worker, zmq.Context() as ctx, ctx.socket(zmq.SUB) as subscriber:
            subscriber.setsockopt(zmq.CONFLATE, 1)
            subscriber.setsockopt(zmq.SUBSCRIBE, b'')
            subscriber.connect(args.endpoint)
            while True:
                current = None
                if subscriber.poll(15):
                    try:
                        jpeg = base64.b64decode(subscriber.recv_json()['images']['front'], validate=True)
                        current = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
                    except (KeyError, ValueError, TypeError, binascii.Error, cv2.error):
                        pass
                valid_frame = current is not None
                if valid_frame:
                    frame = current
                    frame_received = monotonic()
                    frame_number += 1
                    frame_size = [frame.shape[1], frame.shape[0]]
                    if saved and frame_size != saved['size']:
                        print('Frame resolution changed. Recalibrate the white zone.', flush=True)
                        zone = saved = None
                        zone_version += 1
                        result_time = 0.0
                        last_box = None
                        history.clear()
                        barcode_history.clear()

                now = monotonic()
                if pending is not None and pending[0].done():
                    future, measured_at, measured_version = pending
                    pending = None
                    candidates, detections, excluded, codes, inference_ms = future.result()
                    if measured_version == zone_version and now - measured_at <= MAX_RESULT_AGE:
                        result_time = measured_at
                        result_candidates = candidates
                        strong_count = len(detections)
                        ignored_count = excluded
                        result_status = 'NO PARCEL NEAR ZONE' if excluded else 'NO PARCEL DETECTED'
                        if strong_count > 1:
                            result_status = 'MULTIPLE PARCELS'
                            last_box = None
                        elif not strong_count and candidates:
                            result_status = 'LOW CONFIDENCE'
                        result_corners = None
                        bounds = None
                        if strong_count == 1:
                            detection = detections[0]
                            inside, result_corners = parcel_measurement(zone, detection)
                            last_box = (measured_at, result_corners)
                            result_color = (0, 200, 0) if inside else (0, 100, 255)
                            result_status = 'AT EDGE / OUTSIDE'
                            if inside:
                                result_status = 'IN ZONE / WAITING FOR STILLNESS'
                                bounds = np.array(detection['xyxy_px'])
                        if update_stillness(history, bounds, measured_at, missed_only=not detections):
                            result_status = 'ACT1->ACT2: VISION PASS'
                            if args.expected_code:
                                codes &= {args.expected_code}
                        else:
                            codes = set()
                        barcode_history.append(codes)
                        if len(barcode_history) == barcode_history.maxlen and set.intersection(*barcode_history):
                            result_status = 'ACT2->ACT3: VISION PASS'
                    else:
                        result_time = 0.0
                        history.clear()
                        barcode_history.clear()

                live = frame is not None and now - frame_received <= MAX_RESULT_AGE
                if live and zone is not None and pending is None and frame_number != submitted_frame:
                    pending = (worker.submit(detect_frame, detector, frame, decoder, zone), frame_received, zone_version)
                    submitted_frame = frame_number

                canvas = frame.copy() if frame is not None else np.zeros((480, 640, 3), dtype=np.uint8)
                if zone is not None:
                    cv2.polylines(canvas, [zone.astype(np.int32)], True, (255, 200, 0), 2)
                for x, y in clicks:
                    cv2.circle(canvas, (x, y), 4, (255, 200, 0), -1)

                status = 'NO CURRENT FRAME' if not live else 'MARK WHITE ZONE'
                details = ''
                if live and zone is not None:
                    if now - result_time <= MAX_RESULT_AGE:
                        status = result_status
                        details = (f'Near zone: {len(result_candidates)} | At or above {HANDOFF_CONFIDENCE:.2f}: '
                                   f'{strong_count} | Ignored: {ignored_count}')
                        if not strong_count and last_box and now - last_box[0] <= BOX_HOLD_SECONDS:
                            draw_candidate(canvas, last_box[1], 'LAST SEEN', (160, 160, 160))
                        for candidate in result_candidates:
                            confidence = candidate['confidence']
                            if strong_count == 1 and confidence >= HANDOFF_CONFIDENCE:
                                corners, color = result_corners, result_color
                            else:
                                corners = np.asarray(candidate['corners_px'])
                                color = (255, 160, 70) if confidence < HANDOFF_CONFIDENCE else (0, 200, 255)
                            draw_candidate(canvas, corners, f'{confidence:.2f}', color)
                    else:
                        status = 'DETECTING / WAITING FOR FRESH RESULT'

                if status != last_status:
                    print(status, flush=True)
                    last_status = status
                cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 55 if details else 35), (0, 0, 0), -1)
                cv2.putText(canvas, status, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                if details:
                    cv2.putText(canvas, details, (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                if inference_ms is not None:
                    cv2.putText(canvas, f'{inference_ms:.0f} ms', (canvas.shape[1] - 90, 24),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
                cv2.imshow(window, canvas)
                key = cv2.waitKey(1) & 0xff
                if key == ord('q') or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == ord('r'):
                    clicks.clear()
                    history.clear()
                    barcode_history.clear()
                    zone = saved = None
                    zone_version += 1
                    result_time = 0.0
                    last_box = None
                if key in (10, 13) and len(clicks) == 4 and live:
                    candidate = np.asarray(clicks, dtype=np.int32)
                    if cv2.isContourConvex(candidate) and cv2.contourArea(candidate) > 100:
                        zone = candidate.astype(np.float32)
                        saved = {'size': frame_size, 'corners': clicks.copy()}
                        args.zone.write_text(json.dumps(saved), encoding='utf-8')
                    else:
                        print('Click four distinct corners in clockwise or counterclockwise order.', flush=True)
                    clicks.clear()
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
