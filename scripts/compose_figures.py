"""将已有的论文 PNG/JPEG 等比排成一张图，按输入顺序从左到右、从上到下。"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


def compose(paths, columns=2, width=2400, labels=True):
    """每行以最高图定高，保留整幅坐标和图例，透明背景合成到白底。"""
    if not 1 <= len(paths) <= 26 or not 1 <= columns <= 6 or not 640 <= width <= 6000:
        raise ValueError("支持 1–26 幅图，1–6 列，宽度为 640–6000 像素")
    columns = min(columns, len(paths))
    gap = max(10, width // 80)
    cell = (width - (columns + 1) * gap) // columns
    head = max(26, cell // 17) if labels else 0
    sizes = []
    for f in paths:
        with Image.open(f) as im:
            w, h = im.size
            if im.getexif().get(274, 1) in (5, 6, 7, 8):
                w, h = h, w
            sizes.append(max(1, round(h * cell / w)))
    heights = [max(sizes[i:i+columns]) for i in range(0, len(paths), columns)]
    height = gap + sum(h + head + gap for h in heights)
    if width * height > 80000000:
        raise ValueError("画布过大，请减小 --width 或拆成多张图")
    out = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(out)
    if labels:
        from matplotlib import font_manager
        font = ImageFont.truetype(font_manager.findfont(
            font_manager.FontProperties(family="DejaVu Sans", weight="bold")),
            max(16, int(head * .65)))
    for i, path in enumerate(paths):
        row, col = divmod(i, columns)
        x = gap + col * (gap + cell)
        y = gap + sum(heights[:row]) + row * (head + gap)
        if labels:
            draw.text((x, y), f"({chr(97+i)})", font=font, fill="#152E41", anchor="lt")
        with Image.open(path) as im:
            thumb = ImageOps.exif_transpose(im).convert("RGBA").resize(
                (cell, sizes[i]), Image.Resampling.LANCZOS)
            out.paste(thumb, (x, y + head + (heights[row] - sizes[i]) // 2), thumb)
    return out


def self_test():
    from io import BytesIO
    files = []
    for size, color in [((20, 10), "red"), ((10, 20), "blue"), ((5, 5), "green")]:
        f = BytesIO()
        Image.new("RGB", size, color).save(f, format="PNG")
        files.append(f)
    result = compose(files, 2, 830, False)
    if result.size != (830, 1230):
        raise AssertionError(result.size)
    for color, count in [((255, 0, 0), 80000), ((0, 0, 255), 320000),
                         ((0, 128, 0), 160000)]:
        if dict((v, k) for k, v in result.getcolors())[color] != count:
            raise AssertionError("图像被裁切或形变")
    print("PASS  montage geometry / full image area / incomplete row")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="*")
    parser.add_argument("--cols", type=int, default=2)
    parser.add_argument("--width", type=int, default=2400)
    parser.add_argument("--out", type=Path, default=Path("build/montage.png"))
    parser.add_argument("--no-labels", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.images:
        parser.error("请按阅读顺序传入图像")
    if args.out.suffix.lower() != ".png" or args.out.resolve() in {
            p.resolve() for p in args.images}:
        parser.error("请使用不同于输入图的 PNG 输出路径")
    try:
        result = compose(args.images, args.cols, args.width, not args.no_labels)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        result.save(args.out)
    except (ImportError, OSError, ValueError) as exc:
        parser.error(str(exc))
    print(args.out, result.size)


if __name__ == "__main__":
    main()
