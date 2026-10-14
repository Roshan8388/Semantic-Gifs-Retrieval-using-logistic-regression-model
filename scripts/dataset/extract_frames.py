
from pathlib import Path
from PIL import Image, ImageSequence

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "raw"
OUTPUT_DIR = BASE_DIR / "data" / "processed" / "frames"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

gif_files = sorted(DATA_DIR.glob("*.gif"))
total_saved = 0

for gif_path in gif_files:
    try:
        with Image.open(gif_path) as gif:
            frames = [frame.copy().convert("RGB")
                      for frame in ImageSequence.Iterator(gif)]

            if not frames:
                print(f"Skipped {gif_path.name}: no frames")
                continue

            # Choose beginning, middle, and end positions.
            indices = sorted(set([
                0,
                len(frames) // 2,
                len(frames) - 1
            ]))

            gif_output = OUTPUT_DIR / gif_path.stem
            gif_output.mkdir(parents=True, exist_ok=True)

            for index in indices:
                output_path = gif_output / f"frame_{index:03d}.jpg"
                frames[index].save(output_path, quality=90)
                total_saved += 1

            print(f"{gif_path.name}: extracted {len(indices)} frames")

    except Exception as error:
        print(f"Failed {gif_path.name}: {error}")

print(f"\nTotal frames saved: {total_saved}")
print(f"Output directory: {OUTPUT_DIR}")
