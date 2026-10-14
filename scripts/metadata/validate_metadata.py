
from pathlib import Path
import csv
from collections import Counter

PROJECT_DIR = Path(__file__).resolve().parents[2]
METADATA_FILE = PROJECT_DIR / "data" / "processed" / "metadata.csv"

EXPECTED_COUNTS = {
    "confusion": 7,
    "happy_excited": 8,
    "frustration": 5,
    "sad": 6,
    "sarcasm": 6,
}

with METADATA_FILE.open("r", newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))

print("Total records:", len(rows))

# Check IDs
ids = [row["gif_id"] for row in rows]
print("Unique IDs:", len(set(ids)))
print("Duplicate IDs:", sorted({
    gif_id for gif_id in ids if ids.count(gif_id) > 1
}))

# Check category counts
actual_counts = Counter(row["category"] for row in rows)
print("\nCategory counts:")
for category, expected in EXPECTED_COUNTS.items():
    actual = actual_counts.get(category, 0)
    status = "Correct" if actual == expected else "Mismatch"
    print(f"{category}: {actual} (expected {expected}) [{status}]")

# Check frame paths
missing_frames = []
empty_frame_rows = []

for row in rows:
    paths = [p for p in row["frame_paths"].split(";") if p.strip()]

    if not paths:
        empty_frame_rows.append(row["gif_id"])
        continue

    for relative_path in paths:
        # Metadata paths use Windows-style separators.
        relative_path = relative_path.replace("\\", "/")
        frame_path = PROJECT_DIR / relative_path

        if not frame_path.is_file():
            missing_frames.append(str(frame_path))

print("\nRows without frame paths:", empty_frame_rows)
print("Missing frame files:", len(missing_frames))

for path in missing_frames[:10]:
    print("  ", path)

# Check descriptions
blank_descriptions = sum(
    not row["description"].strip() for row in rows
)
print("Blank descriptions:", blank_descriptions)

passed = (
    len(rows) == 32
    and len(set(ids)) == 32
    and all(
        actual_counts.get(category, 0) == count
        for category, count in EXPECTED_COUNTS.items()
    )
    and not missing_frames
    and not empty_frame_rows
)

print("\nRESULT:", "PASS" if passed else "CHECK REQUIRED")
