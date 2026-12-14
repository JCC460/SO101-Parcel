"""Read a local file or RTSP stream and publish JPEG frames on loopback."""
import argparse
import base64
import time
import cv2
import zmq

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source')
    parser.add_argument('--triptych', action='store_true', help='Extract middle view from three vertically stacked cameras')
    args = parser.parse_args()
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise SystemExit('Video input unavailable')
    period = 1 / (cap.get(cv2.CAP_PROP_FPS) or 30)
    with zmq.Context() as context, context.socket(zmq.PUB) as socket:
        socket.setsockopt(zmq.SNDHWM, 2)
        socket.bind('tcp://127.0.0.1:5555')
        time.sleep(1)
        try:
            while True:
                start = time.monotonic()
                ok, frame = cap.read()
                if not ok:
                    break
                if args.triptych:
                    h = frame.shape[0]
                    frame = frame[h//3:2*h//3]
                ok, jpeg = cv2.imencode('.jpg', frame)
                if ok:
                    socket.send_json({'images': {'front': base64.b64encode(jpeg).decode('ascii')}})
                time.sleep(max(0, period - (time.monotonic()-start)))
        finally:
            cap.release()

if __name__ == '__main__':
    main()
