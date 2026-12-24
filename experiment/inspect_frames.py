
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
FRAMES_DIR = ROOT / "data" / "processed" / "frames"
OUTPUT = ROOT / "experiment" / "sample_frames.jpg"

paths = sorted(FRAMES_DIR.glob("*/*.jpg"))[:30]

if not paths:
    raise FileNotFoundError(f"No JPG frames found in {FRAMES_DIR}")

thumb_w, thumb_h = 220, 180
label_h = 30
columns = 3
rows = (len(paths) + columns - 1) // columns

sheet = Image.new(
    "RGB",
    (columns * thumb_w, rows * (thumb_h + label_h)),
    "white",
)
draw = ImageDraw.Draw(sheet)

for i, path in enumerate(paths):
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((thumb_w, thumb_h))

    x = (i % columns) * thumb_w
    y = (i // columns) * (thumb_h + label_h)

    sheet.paste(im, (x, y))
    draw.text(
        (x + 5, y + thumb_h + 5),
        f"{path.parent.name}/{path.name}",
        fill="black",
    )

sheet.save(OUTPUT)
print(f"Saved contact sheet: {OUTPUT}")
print(f"Frames included: {len(paths)}")
