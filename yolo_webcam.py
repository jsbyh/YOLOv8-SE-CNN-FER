# -*- coding: utf-8 -*-
"""
yolo_webcam.py - Real-time webcam face expression recognition

YOLO face detection + CNN with SE attention on live video.
Press Q or ESC to quit.
"""

import cv2, torch, time
from pathlib import Path

from yolo_inference import FaceDetector, EmotionClassifier, COLORS, CNN_MODEL


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Real-time webcam expression recognition")
    ap.add_argument("--cam", type=int, default=0, help="camera index (default 0)")
    ap.add_argument("--conf", type=float, default=0.5, help="YOLO detection threshold")
    ap.add_argument("--resize", type=float, default=0.5, help="frame resize factor for speed")
    ap.add_argument("--display-fps", action="store_true", help="show FPS on screen")
    ap.add_argument("--model", default=str(CNN_MODEL), help="CNN + SE model path (reduction=16)")
    args = ap.parse_args()

    print("[INIT] loading models...")
    det = FaceDetector(conf=args.conf)
    clf = EmotionClassifier(model_path=args.model)
    print("[INIT] models loaded, starting camera...")

    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        print(f"[ERR] cannot open camera {args.cam}")
        return

    # Try higher resolution for better face detection
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    fps_counter = 0
    fps_timer = time.time()
    fps_display = 0
    print("[INFO] running. Press Q or ESC to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERR] failed to read frame")
            break

        h, w = frame.shape[:2]
        fps_counter += 1

        # Resize frame for faster processing
        if args.resize != 1.0:
            small = cv2.resize(frame, None, fx=args.resize, fy=args.resize)
        else:
            small = frame

        # Detect faces
        faces = det.detect(small)

        # Scale factor for drawing on original frame
        sf = 1.0 / args.resize

        for (x1, y1, x2, y2, fc) in faces:
            # Scale coords back to original
            x1_o, y1_o = int(x1 * sf), int(y1 * sf)
            x2_o, y2_o = int(x2 * sf), int(y2 * sf)

            # Crop face from original frame (for best quality)
            m = int(min(x2_o-x1_o, y2_o-y1_o) * 0.1)
            crop = frame[max(0,y1_o-m):min(h,y2_o+m), max(0,x1_o-m):min(w,x2_o+m)]
            if crop.size == 0:
                continue

            # Classify emotion
            em, ec, _ = clf.predict(crop)

            # Draw
            color = COLORS.get(em, (0, 255, 0))
            cv2.rectangle(frame, (x1_o, y1_o), (x2_o, y2_o), color, 2)
            label = f"{em} ({ec:.0%})"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(frame, (x1_o, y1_o-th-10), (x1_o+tw+10, y1_o), color, -1)
            cv2.putText(frame, label, (x1_o+5, y1_o-5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

        # FPS display
        if args.display_fps and time.time() - fps_timer >= 1.0:
            fps_display = fps_counter
            fps_counter = 0
            fps_timer = time.time()
        if args.display_fps:
            cv2.putText(frame, f"FPS: {fps_display}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

        # Show face count
        cv2.putText(frame, f"Faces: {len(faces)}", (10, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

        cv2.imshow("YOLO + CNN + SE Expression Recognition", frame)

        key = cv2.waitKey(5) & 0xFF  # small delay for better key capture
        if key == ord("q") or key == 27:  # q or ESC
            break

    cap.release()
    # Force close all OpenCV windows (Windows compatibility fix)
    cv2.destroyAllWindows()
    cv2.waitKey(1)  # Process window events to force close
    print("[DONE] webcam closed")


if __name__ == "__main__":
    main()

