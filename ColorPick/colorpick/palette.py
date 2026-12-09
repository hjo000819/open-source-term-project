"""Extract dominant colors using OpenCV K-Means and HSV grouping."""
from __future__ import annotations
import io
import numpy as np
import cv2
from PIL import Image, ImageDraw


def extract_palette(image: Image.Image, count: int = 5, max_side: int = 320):
    """Return colors ordered by approximate pixel share: [{rgb,hex,percent}]."""
    if not 2 <= count <= 10:
        raise ValueError('count must be between 2 and 10')
    rgb_image = image.convert('RGB')
    rgb_image.thumbnail((max_side, max_side))
    pixels = np.asarray(rgb_image, dtype=np.uint8).reshape(-1, 3)
    if len(pixels) == 0:
        raise ValueError('empty image')
    unique = np.unique(pixels, axis=0)
    k = min(count, len(unique))
    data = np.ascontiguousarray(pixels, dtype=np.float32)
    cv2.setRNGSeed(42)
    _, labels, centers = cv2.kmeans(
        data, k, None,
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 35, 0.2),
        5, cv2.KMEANS_PP_CENTERS,
    )
    amounts = np.bincount(labels.flatten(), minlength=k)
    order = np.argsort(-amounts)
    result = []
    for index in order:
        rgb = tuple(int(v) for v in np.clip(np.rint(centers[index]), 0, 255))
        result.append({'rgb': rgb, 'hex': '#%02X%02X%02X' % rgb,
                       'percent': round(100 * int(amounts[index]) / len(pixels), 2)})
    return result


def palette_png(colors, width=900, height=180):
    """Render a labeled palette to PNG bytes."""
    output = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(output)
    for i, item in enumerate(colors):
        x0 = round(i * width / len(colors))
        x1 = round((i + 1) * width / len(colors))
        draw.rectangle((x0, 0, x1, height - 48), fill=item['rgb'])
        draw.text((x0 + 8, height - 38), item['hex'], fill='#202020')
        draw.text((x0 + 8, height - 20), f"{item['percent']:.1f}%", fill='#555555')
    stream = io.BytesIO()
    output.save(stream, format='PNG')
    return stream.getvalue()


def extract_all_color_groups(image: Image.Image, max_side: int = 480, min_percent: float = 0.08):
    """Group pixels by HSV hue, saturation and brightness, preserving smaller regions."""
    rgb_image = image.convert('RGB')
    rgb_image.thumbnail((max_side, max_side))
    pixels = np.asarray(rgb_image, dtype=np.uint8).reshape(-1, 3)
    if not len(pixels):
        raise ValueError('empty image')
    hsv = cv2.cvtColor(pixels.reshape(1, -1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3)
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    hue_group = np.minimum(h.astype(np.int32) // 10, 17)
    sat_group = (s >= 115).astype(np.int32)
    light_group = (v >= 135).astype(np.int32)
    ids = np.where(s < 35, 72 + np.minimum(v.astype(np.int32) // 64, 3),
                   hue_group * 4 + sat_group * 2 + light_group)
    unique, counts = np.unique(ids, return_counts=True)
    result = []
    for group_id, n in zip(unique, counts):
        percent = 100.0 * int(n) / len(pixels)
        if percent < min_percent:
            continue
        group_pixels = pixels[ids == group_id]
        rgb = tuple(int(x) for x in np.median(group_pixels, axis=0).astype(np.uint8))
        result.append({'rgb': rgb, 'hex': '#%02X%02X%02X' % rgb,
                       'percent': round(percent, 2)})
    return sorted(result, key=lambda x: -x['percent'])
