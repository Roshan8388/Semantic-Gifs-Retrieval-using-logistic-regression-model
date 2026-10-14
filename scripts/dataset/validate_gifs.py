
from pathlib import Path
from PIL import Image, UnidentifiedImageError

DATA_DIR = Path(__file__).parent / "data" / "raw"
gif_files = sorted(DATA_DIR.glob("*.gif"))

valid = []
invalid = []

for path in gif_files:
    try:
        with Image.open(path) as img:
            if img.format != "GIF":
                invalid.append((path.name, f"Detected format: {img.format}"))
                continue

            # Verify that Pillow can decode the GIF data
            img.verify()
            valid.append(path.name)

    except (UnidentifiedImageError, OSError, ValueError) as error:
        invalid.append((path.name, str(error)))

print(f"Total GIFs checked: {len(gif_files)}")
print(f"Valid GIFs: {len(valid)}")
print(f"Invalid GIFs: {len(invalid)}")

if invalid:
    print("\nFiles needing attention:")
    for filename, reason in invalid:
        print(f"- {filename}: {reason}")
else:
    print("\nAll GIF files passed integrity validation.")
