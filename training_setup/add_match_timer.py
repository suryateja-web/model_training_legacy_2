# add_match_timer.py
# Usage:
#   python3 add_match_timer.py input.jpg out.jpg /path/to/font.ttf
#   python3 add_match_timer.py input.jpg out.jpg /path/to/font.ttf 18
#   python3 add_match_timer.py input.jpg out.jpg /path/to/font.ttf 0.6
#   python3 add_match_timer.py input.jpg out.jpg /path/to/font.ttf 18 0.6
#
# Ensures the FULL phrase width is ~0.20–0.30 of image width when rendered.

import random
import numpy as np
import cv2
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def parse_n_opacity(arg3=None, arg4=None):
    n = None
    opacity = None
    if arg3 is None:
        return n, opacity

    try:
        n_candidate = int(arg3)
        if 0 <= n_candidate <= 30:
            n = n_candidate
        else:
            raise ValueError
    except ValueError:
        opacity = float(arg3)

    if arg4 is not None:
        opacity = float(arg4)

    return n, opacity

def draw_match_timer_ttf(base_bgr, font_path, n=None, opacity=None, seed=None):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    H, W = base_bgr.shape[:2]

    if n is None:
        n = random.randint(0, 30)
    n = int(clamp(int(n), 0, 30))

    if opacity is None:
        opacity = random.uniform(0.95, 1.0)  # HUD is basically opaque
    opacity = float(clamp(opacity, 0.0, 1.0))

    left = "Match starts in "
    mid = f"{n}"
    right = " seconds"
    full = left + mid + right

    # Convert to PIL
    base_rgb = cv2.cvtColor(base_bgr, cv2.COLOR_BGR2RGB)
    base_pil = Image.fromarray(base_rgb).convert("RGBA")
    overlay = Image.new("RGBA", base_pil.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # ---- FORCE rendered width fraction to 0.20–0.30 of image width ----
    target_frac = random.uniform(0.20, 0.30)
    # rotation effect: sometimes slightly smaller
    target_frac *= (1.0 - random.uniform(0.0, 0.08))
    target_w = int(W * target_frac)

    # Search for a font size that produces ~target_w width
    # Bounds chosen to cover typical HUD sizes.
    lo_px = 10
    hi_px = int(H * 0.20)  # 20% height is a very safe upper bound

    # If font fails to load, fall back; still works but less accurate
    def load_font(px):
        try:
            return ImageFont.truetype(str(font_path), px)
        except Exception:
            return ImageFont.load_default()

    # stroke tied to font size (outlined HUD)
    def measure_width(px):
        font = load_font(px)
        stroke_w = int(clamp(round(px * 0.12), 2, 10))
        bb = draw.textbbox((0, 0), full, font=font, stroke_width=stroke_w)
        w = bb[2] - bb[0]
        h = bb[3] - bb[1]
        return w, h, font, stroke_w

    # Binary search
    best = None
    for _ in range(16):
        mid_px = (lo_px + hi_px) // 2
        w, h, font, stroke_w = measure_width(mid_px)
        best = (w, h, font, stroke_w, mid_px)
        if w < target_w:
            lo_px = mid_px + 1
        else:
            hi_px = mid_px - 1

    # Use best found
    w, h, font, stroke_w, font_px = best

    # Colors (RGBA)
    white = (245, 245, 245, int(255 * opacity))
    yellow = (255, 235, 0, int(255 * opacity))
    stroke = (0, 0, 0, int(255 * opacity))

    # Position: top-center, small jitter
    x = (W - w) // 2 + random.randint(-int(0.01 * W), int(0.01 * W))
    y = int(0.14 * H) + random.randint(-int(0.01 * H), int(0.01 * H))
    x = clamp(x, 0, max(0, W - w - 1))
    y = clamp(y, 0, max(0, H - h - 1))

    # Measure left/mid widths for colored N placement
    bbL = draw.textbbox((0, 0), left, font=font, stroke_width=stroke_w)
    wL = bbL[2] - bbL[0]
    bbM = draw.textbbox((0, 0), mid, font=font, stroke_width=stroke_w)
    wM = bbM[2] - bbM[0]

    draw.text((x, y), left, font=font, fill=white, stroke_width=stroke_w, stroke_fill=stroke)
    draw.text((x + wL, y), mid, font=font, fill=yellow, stroke_width=stroke_w, stroke_fill=stroke)
    draw.text((x + wL + wM, y), right, font=font, fill=white, stroke_width=stroke_w, stroke_fill=stroke)

    composed = Image.alpha_composite(base_pil, overlay)

    out_rgb = np.array(composed.convert("RGB"))
    out_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)

    # slight blur rarely
    if random.random() < 0.05:
        k = random.choice([3, 5])
        out_bgr = cv2.GaussianBlur(out_bgr, (k, k), 0)

    bbox = (int(x), int(y), int(x + w), int(y + h))
    return out_bgr, bbox

def main(in_path, out_path, font_path, arg3=None, arg4=None):
    img = cv2.imread(str(in_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {in_path}")

    n, opacity = parse_n_opacity(arg3, arg4)
    out, bbox = draw_match_timer_ttf(img, font_path=font_path, n=n, opacity=opacity)

    cv2.imwrite(str(out_path), out)
    print("TEXT bbox (x1, y1, x2, y2):", bbox)

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 4:
        print("Usage: python3 add_match_timer.py <input_image> <output_image> <font.ttf> [N_or_opacity] [opacity]")
        raise SystemExit(1)

    in_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    font_path = Path(sys.argv[3])
    arg3 = sys.argv[4] if len(sys.argv) >= 5 else None
    arg4 = sys.argv[5] if len(sys.argv) >= 6 else None

    main(in_path, out_path, font_path, arg3, arg4)
