# -*- coding: utf-8 -*-
"""
yolo_inference.py - YOLO face detection + CNN emotion classification

pipeline:
  image -> YOLO detection -> crop face -> resize 48x48 -> CNN classify -> show

usage:
    python yolo_inference.py                        # file dialog
    python yolo_inference.py --image img.jpg        # direct file
    python yolo_inference.py --image img.jpg --nosave
    python yolo_inference.py --conf 0.3
"""

import argparse, cv2, torch, numpy as np
from pathlib import Path
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from ultralytics import YOLO
from models.cnn import FaceExpressionCNN
from utils.dataset import EMOTIONS

# ====== config ======
YOLO_MODEL = Path(__file__).parent / "yolov8n-face.pt"
CNN_MODEL = Path(__file__).resolve().parent / "checkpoints" / "aug_se" / "best_model.pt"


class FaceDetector:
    """YOLOv8 face detection"""
    def __init__(self, model_path=YOLO_MODEL, conf=0.5):
        self.model = YOLO(str(model_path))
        self.conf = conf

    def detect(self, img):
        """return list of [(x1,y1,x2,y2,conf)]"""
        r = self.model(img, conf=self.conf, verbose=False)
        faces = []
        for res in r:
            for b in res.boxes:
                x1,y1,x2,y2 = map(int, b.xyxy[0].tolist())
                faces.append((x1,y1,x2,y2, b.conf[0].item()))
        return faces


class EmotionClassifier:
    """CNN + SE emotion classifier (reduction=16)."""
    def __init__(self, model_path=CNN_MODEL):
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = FaceExpressionCNN(7, use_se=True, se_reduction=16).to(self.dev)
        self.model.load_state_dict(torch.load(model_path, map_location=self.dev, weights_only=True))
        self.model.eval()
        print(f"[CNN + SE] device: {self.dev}; model: {model_path}")

    def predict(self, face):
        g = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, (48,48)).astype(np.float32) / 255.0
        t = torch.from_numpy(g).unsqueeze(0).unsqueeze(0).to(self.dev)
        with torch.no_grad():
            o = self.model(t)
            p = torch.softmax(o, dim=1)[0]
            idx = o.argmax(dim=1).item()
        return EMOTIONS[idx], p[idx].item(), p.cpu().numpy()


def select_image():
    import tkinter as tk
    from tkinter import filedialog
    r = tk.Tk(); r.withdraw(); r.attributes("-topmost",True)
    p = filedialog.askopenfilename(title="select image",filetypes=[("images","*.jpg *.png *.bmp")])
    r.destroy()
    return p


COLORS = {"Angry":(231,76,60),"Disgust":(155,89,182),"Fear":(243,156,18),
          "Happy":(46,204,113),"Sad":(52,152,219),"Surprise":(26,188,156),"Neutral":(149,165,166)}


def draw(img, results):
    """draw boxes and labels"""
    out = img.copy()
    for x1,y1,x2,y2,fc,em,ec in results:
        c = COLORS.get(em, (0,255,0))
        cv2.rectangle(out, (x1,y1), (x2,y2), c, 2)
        label = f"{em} ({ec:.0%})"
        (tw,th),_ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(out, (x1,y1-th-10), (x1+tw+10,y1), c, -1)
        cv2.putText(out, label, (x1+5,y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
    return out


def predict(img_path, conf=0.5, save=True, model_path=CNN_MODEL):
    det = FaceDetector(conf=conf)
    clf = EmotionClassifier(model_path=model_path)
    img = cv2.imread(str(img_path))
    if img is None: print(f"[ERR] cannot read {img_path}"); return
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h,w = img.shape[:2]
    print(f"[IN] {img_path} ({w}x{h})")

    faces = det.detect(img)
    print(f"[YOLO] {len(faces)} face(s) detected")

    if len(faces) == 0:
        print("[WARN] no face, fallback to whole image")
        em,ec,pr = clf.predict(img)
        print(f"[RES] whole image: {em} ({ec:.1%})")
        fig,ax = plt.subplots(figsize=(8,6))
        ax.imshow(rgb); ax.set_title(f"no face, whole img: {em} ({ec:.1%})"); ax.axis("off")
        if save:
            sp = Path(img_path).parent / f"{Path(img_path).stem}_yolo.png"
            plt.savefig(sp, dpi=150, bbox_inches="tight"); print(f"[save] {sp}")
        plt.show(); return

    res = []
    last_p, last_em, last_ec = None, "", 0.0
    for i,(x1,y1,x2,y2,fc) in enumerate(faces):
        m = int(min(x2-x1, y2-y1)*0.1)
        crop = img[max(0,y1-m):min(h,y2+m), max(0,x1-m):min(w,x2+m)]
        em,ec,p = clf.predict(crop)
        res.append((x1,y1,x2,y2,fc,em,ec))
        print(f"  face{i+1}: [{em}] {ec:.1%} (box:({x1},{y1})-({x2},{y2}), det:{fc:.1%})")
        last_p, last_em, last_ec = p, em, ec

    result = draw(rgb, res)
    fig,axes = plt.subplots(1,2,figsize=(14,6))
    axes[0].imshow(rgb); axes[0].set_title(f"original ({w}x{h})"); axes[0].axis("off")
    axes[1].imshow(result); axes[1].set_title("result"); axes[1].axis("off")
    if save:
        sp = Path(img_path).parent / f"{Path(img_path).stem}_yolo.png"
        plt.savefig(sp, dpi=150, bbox_inches="tight"); print(f"[save] {sp}")

    if len(faces) == 1:
        fig2,ax2 = plt.subplots(figsize=(8,4))
        bc = ["#e74c3c","#9b59b6","#f39c12","#2ecc71","#3498db","#1abc9c","#95a5a6"]
        bars = ax2.barh(EMOTIONS, last_p, color=bc)
        bars[EMOTIONS.index(last_em)].set_edgecolor("black")
        bars[EMOTIONS.index(last_em)].set_linewidth(3)
        ax2.set_xlim(0,1); ax2.set_xlabel("probability")
        ax2.set_title(f"predicted: {last_em} ({last_ec:.1%})", fontweight="bold")
        if save:
            sp2 = Path(img_path).parent / f"{Path(img_path).stem}_yolo_probs.png"
            plt.savefig(sp2, dpi=150, bbox_inches="tight")
        plt.show()

    plt.show()
    print("[DONE]")


def main():
    ap = argparse.ArgumentParser(description="YOLO + CNN facial expression recognition")
    ap.add_argument("--image", default=None, help="image path (dialog if empty)")
    ap.add_argument("--conf", type=float, default=0.5, help="YOLO detection threshold")
    ap.add_argument("--nosave", action="store_true", help="skip saving result")
    ap.add_argument("--model", default=str(CNN_MODEL), help="CNN + SE model path (reduction=16)")
    args = ap.parse_args()

    if args.image is None:
        args.image = select_image()
        if not args.image: print("cancelled"); return

    predict(args.image, args.conf, not args.nosave, model_path=args.model)


if __name__ == "__main__":
    main()

