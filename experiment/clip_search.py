
from pathlib import Path
from collections import defaultdict

import clip
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
FRAMES_DIR = ROOT / "data" / "processed" / "frames"

QUERIES = [
    "a scared dog looking frightened",
    "a shocked person with a surprised expression",
    "someone panicking because they are unprepared",
    "a person laughing happily",
]

device = "cpu"
print("Loading CLIP...")
model, preprocess = clip.load("ViT-B/32", device=device)
model.eval()

# Collect every GIF's frames
gif_frames = defaultdict(list)

for path in sorted(FRAMES_DIR.glob("*/*.jpg")):
    gif_frames[path.parent.name].append(path)

if not gif_frames:
    raise FileNotFoundError(f"No frames found in {FRAMES_DIR}")

print(f"Found {len(gif_frames)} GIF folders.")

# Encode frames, processing a small batch to limit memory use
gif_scores = defaultdict(list)
all_frames = [
    (gif_id, path)
    for gif_id, paths in gif_frames.items()
    for path in paths
]

with torch.no_grad():
    for start in range(0, len(all_frames), 8):
        batch_items = all_frames[start:start + 8]
        tensors = []

        for gif_id, path in batch_items:
            with Image.open(path) as image:
                tensors.append(preprocess(image.convert("RGB")))

        image_batch = torch.stack(tensors)
        image_features = model.encode_image(image_batch)
        image_features /= image_features.norm(dim=-1, keepdim=True)

        text_tokens = clip.tokenize(QUERIES)
        text_features = model.encode_text(text_tokens)
        text_features /= text_features.norm(dim=-1, keepdim=True)

        similarities = image_features @ text_features.T

        for row, (gif_id, path) in enumerate(batch_items):
            for q_index, query in enumerate(QUERIES):
                gif_scores[(query, gif_id)].append(
                    similarities[row, q_index].item()
                )

# Rank whole GIFs using their best matching frame
for query in QUERIES:
    ranked = []

    for gif_id in gif_frames:
        scores = gif_scores[(query, gif_id)]
        if scores:
            ranked.append((max(scores), gif_id))

    ranked.sort(reverse=True)

    print(f"\n{'=' * 60}")
    print(f"QUERY: {query}")
    print("=" * 60)

    for rank, (score, gif_id) in enumerate(ranked[:5], start=1):
        print(f"{rank}. {gif_id} | score={score:.4f}")

# Create a visual contact sheet of all retrieved GIFs
OUTPUT = ROOT / "experiment" / "clip_results.jpg"
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

# Collect unique GIF IDs from the top-five results
selected = []
for query in QUERIES:
    ranked = sorted(
        [
            (max(gif_scores[(query, gif_id)]), gif_id)
            for gif_id in gif_frames
            if gif_scores[(query, gif_id)]
        ],
        reverse=True,
    )
    for score, gif_id in ranked[:5]:
        if gif_id not in selected:
            selected.append(gif_id)

thumb_w, thumb_h = 240, 180
label_h = 28
columns = 4
rows = (len(selected) + columns - 1) // columns

sheet = Image.new(
    "RGB",
    (columns * thumb_w, rows * (thumb_h + label_h)),
    "white",
)
draw = ImageDraw.Draw(sheet)

for i, gif_id in enumerate(selected):
    # Use the middle extracted frame as the preview
    paths = sorted(gif_frames[gif_id])
    frame_path = paths[len(paths) // 2]

    with Image.open(frame_path) as image:
        image = image.convert("RGB")
        image.thumbnail((thumb_w, thumb_h))

    x = (i % columns) * thumb_w
    y = (i // columns) * (thumb_h + label_h)

    sheet.paste(image, (x, y))
    draw.text(
        (x + 5, y + thumb_h + 5),
        gif_id,
        fill="black",
    )

sheet.save(OUTPUT)
print(f"\nVisual results saved to: {OUTPUT}")

