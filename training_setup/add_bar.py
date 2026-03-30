import cv2
import numpy as np
import random
from pathlib import Path

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def add_gray_loading_bar(
    img_bgr,
    progress=0.65,
    y_pos="bottom",
    width_frac=(0.50, 0.85),
    height_px=(10, 22),
    x_jitter_px=60,
    y_margin_px=(20, 80),
    track_gray_range=(90, 150),   # unloaded part gray
    fill_gray_range=(160, 230),   # loaded part gray (brighter or darker than track)
    track_alpha=(0.25, 0.6),      # slight transparency
    fill_alpha=(0.9, 1.0),        # opaque
    add_text=False,               # keep False since you don't need text
    seed=None
):
    """
    Returns: (out_img_bgr, (x1,y1,x2,y2)) bbox is bar only (no text).
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    H, W = img_bgr.shape[:2]
    progress = float(clamp(progress, 0.0, 1.0))

    bar_w = int(random.uniform(*width_frac) * W)
    bar_h = int(random.randint(height_px[0], height_px[1]))

    # position
    if y_pos == "bottom":
        margin = random.randint(y_margin_px[0], y_margin_px[1])
        y1 = H - margin - bar_h
    elif isinstance(y_pos, int):
        y1 = clamp(y_pos, 0, H - bar_h - 1)
    else:
        raise ValueError("y_pos must be 'bottom' or an int")

    x1 = clamp((W - bar_w)//2 + random.randint(-x_jitter_px, x_jitter_px), 0, W - bar_w - 1)
    x2, y2 = x1 + bar_w, y1 + bar_h

    # Colors (BGR) - grayscale
    track_g = random.randint(*track_gray_range)
    fill_g  = random.randint(*fill_gray_range)
    track_color = (track_g, track_g, track_g)
    fill_color  = (fill_g,  fill_g,  fill_g)

    # Alphas
    t_alpha = random.uniform(*track_alpha)
    f_alpha = random.uniform(*fill_alpha)

    out = img_bgr.copy()

    # Draw track on overlay and blend
    overlay = out.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), track_color, -1, lineType=cv2.LINE_AA)
    out = cv2.addWeighted(overlay, t_alpha, out, 1 - t_alpha, 0)

    # Draw fill region and blend (opaque-ish)
    fill_w = max(1, int(bar_w * progress))
    fx2 = clamp(x1 + fill_w, x1 + 1, x2)

    overlay2 = out.copy()
    cv2.rectangle(overlay2, (x1, y1), (fx2, y2), fill_color, -1, lineType=cv2.LINE_AA)
    out = cv2.addWeighted(overlay2, f_alpha, out, 1 - f_alpha, 0)

    # Optional: add simple top/bottom subtle line for realism
    if random.random() < 0.6:
        line_g = clamp(track_g + random.randint(-30, 30), 0, 255)
        line_color = (line_g, line_g, line_g)
        cv2.line(out, (x1, y1), (x2, y1), line_color, 1, cv2.LINE_AA)
        cv2.line(out, (x1, y2-1), (x2, y2-1), line_color, 1, cv2.LINE_AA)

    # Text is not needed for your task; if you ever enable it, bbox still stays bar-only.
    if add_text:
        txt = random.choice(["LOADING", "Loading 65%", "Checking..."])
        cv2.putText(out, txt, (x1, max(15, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2, cv2.LINE_AA)

    bbox = (int(x1), int(y1), int(x2), int(y2))
    return out, bbox

def main(in_path, out_path, progress=0.65):
    img = cv2.imread(str(in_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {in_path}")

    out, bbox = add_gray_loading_bar(img, progress=progress, add_text=False)

    cv2.imwrite(str(out_path), out)
    print("BAR bbox only (x1, y1, x2, y2):", bbox)

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python add_bar.py <input_image> <output_image> [progress_0to1]")
        sys.exit(1)

    in_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    prog = float(sys.argv[3]) if len(sys.argv) >= 4 else 0.65
    main(in_path, out_path, progress=prog)

