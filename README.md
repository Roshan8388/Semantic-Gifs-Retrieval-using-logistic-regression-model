# Nunchy

Following an AI and Data Science course, I built a logistic regression model (on top of OpenAI CLIP) to rank reaction GIF search results more semantically. I had a lot of fun putting this together and messing around with how image embeddings and user feedback interact. Here is how I achieved it.

## My goal

I had a folder of around 93 reaction GIFs (`gif_001.gif`, `gif_002.gif`, ...) and I wanted to search them using normal everyday sentences like *"sir asked for homework but i havent done it"* or *"I lost my phone"*, without manually tagging every file.

The catch was that raw CLIP is good at matching literal objects in a picture, not the *reaction mood*. For example, when I searched `"I lost my phone"`, CLIP gave me a GIF of someone holding a phone in bed and someone smiling at their phone. There was a phone in the frame, sure, but the vibe was completely wrong.

So my goal was to build a pipeline that starts with CLIP, lets me rate results as `relevant` or `not_relevant`, and trains a logistic regression model on those clicks so the right reaction GIFs move to the top.

## Each goal and how I solved it

1. **Turning GIFs into vectors without taking forever**
   - *Goal:* Index a whole GIF folder into CLIP embeddings quickly.
   - *Solution:* Instead of encoding every single frame of every GIF, I validated incoming GIFs, removed duplicates using SHA-256 hashes, and extracted just 3 frames per GIF (start, middle, end). Across 93 GIFs that gave me 276 frames, which I encoded into 512-d vectors using OpenAI CLIP (`ViT-B/32`).
   - Before building the full pipeline, I tested this out in `experiment/` by stitching retrieved frames into JPEG contact sheets (`sample_frames.jpg` and `clip_results.jpg`) using Pillow so I could visually check if CLIP was making sense.

2. **Scoring a GIF from multiple frames**
   - *Goal:* Avoid letting one random frame dictate the score for a whole GIF.
   - *Solution:* For the baseline CLIP score, I combined each GIF's best frame with its top-3 frame average: `0.65 * best + 0.35 * top3_mean`.

3. **Testing whether GIF text descriptions help**
   - *Goal:* See if adding text descriptions (`descriptions.csv`) improves search before reranking.
   - *Solution:* I tried a raw blend (`0.55 * best + 0.30 * top3_mean + 0.15 * desc_sim`), and it actually broke the ranking (`P@5` dropped from `0.2258` to `0.0710`). Image-text CLIP scores and text-text CLIP scores are on totally different scales, so the description score overpowered the visual score. Z-score normalizing both signals first (`hybrid_calibrated`) brought `P@5` back up to `0.2000`, though pure visual CLIP still did slightly better in Stage 1.

4. **Ranking results with Logistic Regression**
   - *Goal:* Learn from my own `relevant` and `not_relevant` clicks instead of relying only on zero-shot CLIP.
   - *Solution:* I collected 661 feedback rows across 40 queries in a Streamlit app and trained a `StandardScaler` + `LogisticRegression` classifier (and also compared `RidgeClassifier` in evaluation). Once there are at least 4 labeled ratings spanning both classes, it scores every candidate GIF using 6 features:
     1. CLIP best-frame similarity
     2. Visual similarity to other GIFs I rated `relevant` (for this or similar queries)
     3. Visual similarity to other GIFs I rated `not_relevant`
     4. Prior `relevant` rating for this exact GIF
     5. Prior `not_relevant` rating for this exact GIF
     6. CLIP text similarity between the query and the GIF's description

5. **Preventing data leakage and negation mix-ups**
   - *Goal:* Make sure the model learns honestly and does not confuse opposite queries.
   - *Solution:*
     - **Chronological history:** When building training examples from `relevance_feedback.csv`, each row only sees ratings with strictly earlier timestamps (`t_history < t_row`), so future clicks never leak into past features.
     - **Negation guard:** Similar queries share feedback when their CLIP query similarity is above `0.90` (reaching full weight at `0.98`). That helps when two queries mean the same thing (like *"i am bored with this work"* and *"I am just bored i dont want to work anymore"*), but CLIP embeds `"happy"` and `"not happy"` close together too. So I blocked transfer (`0.0`) whenever one query contains a negation word (`not`, `no`, `never`, `without`) and the other does not.

6. **Inspecting the math and measuring if it actually helped**
   - *Goal:* Actually verify the math and see if reranking beat plain CLIP.
   - *Solution:* Inside `interface/app.py`, each ranked GIF includes an expandable breakdown showing the 6 feature inputs, learned weights, logit `z`, and `P(Relevant)`. I also wrote a leave-one-query-out (LQOO) evaluation script (`evaluation/evaluate.py`) across the 31 queries that had both `relevant` and `not_relevant` ratings.

## How I linked everything together (implementation-ready)

Instead of keeping everything inside one notebook or script, I split the work into modules under `src/nunchy/` so every step feeds cleanly into the next:

- **Data pipeline (`scripts/` -> `src/nunchy/data/`):**
  `scripts/1_import_gifs.py` through `4_build_clip_index.py` (wrapped by `src/nunchy/cli.py build`) import GIFs from `data/incoming/` into `data/raw/`, extract the 3 frames, merge metadata/descriptions, and save the CLIP embeddings and metadata CSVs into `data/processed/`. I also added `scripts/0_setup_demo.py` to generate 6 simple animated GIFs for testing on an empty workspace.
- **Retrieval (`src/nunchy/retrieval/`):**
  Loads the saved frame/description vectors, encodes the search query with CLIP (and caches query vectors in `query_embeddings_cache.npz` so repeat searches do not re-run CLIP text encoding), and returns the initial scored list.
- **Reranking (`src/nunchy/ranking/`):**
  Reads `data/processed/relevance_feedback.csv`, builds the 6-feature matrix for the candidate GIFs, trains the `LogisticRegression` pipeline, and outputs relevance probabilities and feature contributions.
- **Interfaces (`interface/app.py` and `src/nunchy/cli.py`):**
  - `interface/app.py` is the Streamlit search app. It uses lazy CLIP loading (only loading `ViT-B/32` on an uncached query) and `@st.cache_resource` caching for the trained reranker. Saving `Relevant` / `Not relevant` / `Unsure` ratings appends to `relevance_feedback.csv` and retrains the model for the next search.
  - `src/nunchy/cli.py` wraps `search`, `build`, `setup-demo`, and `eval` into a single terminal command.
- **Evaluation (`evaluation/evaluate.py` -> `src/nunchy/evaluation/`):**
  Runs the LQOO benchmark and saves `results.csv`, `summary.csv`, `feature_importance.csv`, and the trained `reranker.joblib`.

### What it looks like

**Search query**

![Search query visuals](assets/search_query.png)

**Search results**

![Search results](assets/search_results.jpg)

### Results on my 93-GIF / 31-query benchmark

| Method | P@5 | P@10 | Recall@5 | Recall@10 | nDCG@5 | nDCG@10 | MRR | MAP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CLIP baseline | 0.2258 | 0.1710 | 0.2970 | 0.4141 | 0.3064 | 0.3532 | 0.4946 | 0.2855 |
| Description hybrid (raw) | 0.0710 | 0.0710 | 0.0684 | 0.1618 | 0.0641 | 0.1015 | 0.1587 | 0.0961 |
| Description hybrid (calibrated) | 0.2000 | 0.1548 | 0.2396 | 0.3797 | 0.2690 | 0.3194 | 0.4582 | 0.2604 |
| Reranker (LQOO - LR) | 0.3871 | 0.2419 | 0.4711 | 0.6054 | 0.4712 | 0.5012 | 0.5930 | 0.4370 |
| Reranker (LQOO - Ridge) | 0.3871 | 0.2516 | 0.4711 | 0.6323 | 0.4820 | 0.5250 | 0.5994 | 0.4570 |

`P@5` went from `0.2258` to `0.3871`, and `MAP` went from `0.2855` to `0.4370` (LR) / `0.4570` (Ridge). From `evaluation/feature_importance.csv`, the biggest learned weight by far is `Prior relevant rating for this GIF` (`+1.2633`), followed by `CLIP best-frame similarity` (`+0.1696`) and `Prior not-relevant rating for this GIF` (`-0.1439`).

## What I needed to build this

Everything I used is listed in `requirements.txt` (Python 3.10+ and Git):

- **PyTorch, Torchvision, OpenAI CLIP (`ViT-B/32`), `ftfy`, `regex`, `tqdm`:** for encoding GIF frames and text queries into 512-d embeddings
- **scikit-learn & joblib:** for `StandardScaler`, `LogisticRegression`, `RidgeClassifier`, and saving the trained reranker
- **NumPy & pandas:** for cosine similarity math, z-score calibration, and reading/writing CSV and `.npy`/`.npz` files
- **Pillow:** for validating GIFs, extracting frames, and making contact sheets in `experiment/`
- **Streamlit:** for the search and rating UI (`interface/app.py`)

## How to run it

```bash
git clone https://github.com/Roshan8388/Semantic-Gifs-Retrieval-using-logistic-regression-model.git
cd Semantic-Gifs-Retrieval-using-logistic-regression-model

pip install -r requirements.txt      # if CLIP fails on setuptools>=82, install "setuptools<82" first
python scripts/0_setup_demo.py       # or drop GIFs into data/incoming/ and run: python src/nunchy/cli.py build
python -m streamlit run interface/app.py
```

CLI search and evaluation can also be run via `python src/nunchy/cli.py search "<query>"` and `python evaluation/evaluate.py`.
