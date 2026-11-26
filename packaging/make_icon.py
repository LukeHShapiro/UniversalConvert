"""Draw the app icon: a blue rounded square with a white arrow from a small
solid square (one file) to a small open square (another kind of file).

Usage: python make_icon.py OUTPUT.ico
"""

import sys

from PIL import Image, ImageDraw

SIZE = 1024
BLUE = (37, 99, 235, 255)
WHITE = (255, 255, 255, 255)


def draw() -> Image.Image:
    img = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((32, 32, SIZE - 32, SIZE - 32), radius=200, fill=BLUE)
    mid = SIZE // 2
    # source: solid square, left
    d.rounded_rectangle((150, mid - 150, 400, mid + 150), radius=40, fill=WHITE)
    # arrow shaft and head, centre
    d.rectangle((440, mid - 34, 600, mid + 34), fill=WHITE)
    d.polygon([(590, mid - 120), (730, mid), (590, mid + 120)], fill=WHITE)
    # target: open square, right
    d.rounded_rectangle((690, mid - 150, 900, mid + 150), radius=40, outline=WHITE, width=56)
    return img


def main() -> int:
    out = sys.argv[1] if len(sys.argv) > 1 else "app.ico"
    sizes = [16, 24, 32, 48, 64, 128, 256]
    big = draw()
    big.save(out, format="ICO", sizes=[(s, s) for s in sizes])
    big.resize((256, 256), Image.LANCZOS).save(out.replace(".ico", ".png"))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
