# run_gate_detector.py
#!/usr/bin/env python3
"""
Standalone script to run the U-Net gate detector without ROS 2.
"""
import argparse
import cv2
import torch

from gate_detector import UNet5, infer_image_enhanced

def main():
    parser = argparse.ArgumentParser(description="Run gate detector on an image")
    parser.add_argument('model_path', help='Path to trained model (.pth file)')
    parser.add_argument('image_path', help='Path to input image')
    parser.add_argument('--device', default='cuda', help='Device to run on (cuda or cpu)')
    parser.add_argument('--corner_thresh', type=float, default=0.2, help='Corner detection threshold')
    args = parser.parse_args()

    # Load model
    model = UNet5()
    model.load_state_dict(torch.load(args.model_path, map_location=args.device))
    model.to(args.device).eval()

    # Read image
    image_bgr = cv2.imread(args.image_path)
    if image_bgr is None:
        raise FileNotFoundError(f"Could not load image: {args.image_path}")

    # Run inference
    gates, _, _ = infer_image_enhanced(
        model,
        image_bgr,
        device=args.device,
        corner_thresh=args.corner_thresh
    )

    print(f"Detected {len(gates)} gates")
    for i, gate in enumerate(gates):
        print(f"Gate {i+1}: {gate}")

if __name__ == '__main__':
    main()
