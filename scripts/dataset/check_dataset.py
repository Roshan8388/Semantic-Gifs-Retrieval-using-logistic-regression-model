
from pathlib import Path

# Locate the folder containing the original GIFs
BASE_DIR = Path(__file__).resolve().parents[2]

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

# Find all GIF files
gif_files = sorted(RAW_DIR.glob("*.gif"))

print(f"Dataset folder: {BASE_DIR}")
print(f"Total GIF files found: {len(gif_files)}")
print("\nFiles:")

for gif in gif_files:
    print(gif.name)

# Check whether all expected filenames exist
expected = {f"gif_{i:03d}.gif" for i in range(1, 33)}
actual = {gif.name for gif in gif_files}

missing = sorted(expected - actual)
unexpected = sorted(actual - expected)

print("\n--- Validation ---")
print("Missing files:", missing if missing else "None")
print("Unexpected files:", unexpected if unexpected else "None")

if len(gif_files) == 32 and not missing and not unexpected:
    print("\nDataset filename check passed!")
else:
    print("\nDataset needs attention.")
