
from pathlib import Path
import csv

PROJECT_DIR = Path(__file__).resolve().parents[2]
GIF_DIR = PROJECT_DIR / "data" / "raw"
FRAME_DIR = PROJECT_DIR / "data" / "processed" / "frames"
OUTPUT_FILE = PROJECT_DIR / "data" / "processed" / "metadata.csv"

def get_category(number):
    if 1 <= number <= 7:
        return "confusion"
    elif 8 <= number <= 14 or number == 26:
        return "happy_excited"
    elif 15 <= number <= 19:
        return "frustration"
    elif 20 <= number <= 25:
        return "sad"
    elif 27 <= number <= 32:
        return "sarcasm"
    return "unknown"

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

rows = []

for gif_path in sorted(GIF_DIR.glob("*.gif")):
    try:
        number = int(gif_path.stem.split("_")[1])
    except (IndexError, ValueError):
        print(f"Skipping unexpected filename: {gif_path.name}")
        continue

    frame_folder = FRAME_DIR / gif_path.stem
    frames = sorted(frame_folder.glob("*.jpg"))

    rows.append({
        "gif_id": gif_path.stem,
        "filename": gif_path.name,
        "category": get_category(number),
        "frame_paths": ";".join(
            str(path.relative_to(PROJECT_DIR)) for path in frames
        ),
        "description": ""
    })

fieldnames = [
    "gif_id",
    "filename",
    "category",
    "frame_paths",
    "description"
]

with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print(f"GIF records created: {len(rows)}")
print(f"Metadata saved to: {OUTPUT_FILE}")
