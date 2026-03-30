#!/usr/bin/env python3
import argparse
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser(description="Evaluate a YOLO model on val set")
    ap.add_argument("--weights", required=True, help="Path to .pt model")
    ap.add_argument("--data", required=True, help="Dataset yaml")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    model = YOLO(args.weights)
    metrics = model.val(data=args.data, imgsz=args.imgsz, device=args.device, plots=True)
    print(metrics)

if __name__ == "__main__":
    main()
