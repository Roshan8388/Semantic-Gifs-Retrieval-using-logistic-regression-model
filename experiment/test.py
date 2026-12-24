
from pathlib import Path

import clip
import torch
from PIL import Image

# Project paths
ROOT = Path(__file__).resolve().parents[1]
FRAMES_DIR = ROOT / "data" / "processed" / "frames"

device = "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)
model.eval()

queries = [
    "a scared dog looking frightened",
    "a shocked person with a surprised expression",
    "a person laughing happily",
]

# Find a few real image frames
image_paths = sorted(FRAMES_DIR.glob("*/*.jpg"))[:12]

if not image_paths:
    raise FileNotFoundError(
        f"No JPG frames found under {FRAMES_DIR}"
    )

images = []
for path in image_paths:
    try:
        with Image.open(path) as image:
            images.append((path, preprocess(image.convert("RGB"))))
    except Exception as error:
        print(f"Skipping {path.name}: {error}")

if not images:
    raise RuntimeError("No readable image frames found.")

image_batch = torch.stack([image for _, image in images])
text_tokens = clip.tokenize(queries)

with torch.no_grad():
    image_features = model.encode_image(image_batch)
    text_features = model.encode_text(text_tokens)

    image_features /= image_features.norm(dim=-1, keepdim=True)
    text_features /= text_features.norm(dim=-1, keepdim=True)

    # Cosine similarity between each frame and each query
    scores = image_features @ text_features.T

for query_index, query in enumerate(queries):
    print(f"\nQUERY: {query}")

    ranked = scores[:, query_index].argsort(descending=True)[:5]

    for rank, image_index in enumerate(ranked, start=1):
        path = images[image_index][0]
        score = scores[image_index, query_index].item()
        print(f"{rank}. {path.parent.name}/{path.name} | {score:.4f}")
