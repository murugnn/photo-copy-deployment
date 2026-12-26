# Photocopy

Find your public-figure lookalike from a photo or webcam capture. Compare up to three distinct people, explore the resemblance scores, and download a side-by-side share card.

Built by [S Murugan](https://murugnn.vercel.app/) with Team WithoutCHAYA.

## Run locally

Use Python 3.10, Git, CMake and a C++ compiler for the dlib dependency.

```sh
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open http://localhost:5000. Camera capture also works over HTTPS. `GET /health` reports the loaded index and models.

Run the production server directly or in Docker.

```sh
gunicorn --bind 0.0.0.0:5000 --workers=1 --threads=4 --preload app:app

docker build -t photocopy .
docker run --rm -p 5000:5000 photocopy
```

The defaults use the shipped index and models. See [`.env.example`](.env.example) for the upload size, port, local gallery fallback, and OpenCV thread limit.

## Matching pipeline

1. The browser downsizes large uploads to an 800px long edge. The server decodes photos in memory, respects EXIF orientation, and bounds both compressed and decoded size.
2. YuNet finds the primary face. The pipeline can recover rotated, tightly cropped or poorly lit photos. Aligned dlib and SFace embeddings are compared against the precomputed gallery.
3. The ranker evaluates the gallery in a single similarity pass per mode. It favors clearer reference photos when scores are close, groups repeated names, and expands its shortlist when duplicates would otherwise leave empty slots.
4. Cross-gender mode searches a different appearance group when there is a usable cue and explicitly shows a full-gallery fallback otherwise. The resemblance percentage is an illustrative display of the model score.
5. A face-centered comparison crop comes back with the result. Portrait downloads happen separately from matching. Shipped portraits have local copies, source links and, where available, precomputed landmark measurements.

Uploads are processed without saving them to disk. Both the comparison preview and share card are session data. The browser creates the share card on demand.

## Portrait gallery

The index includes **7,743 portraits** of **5,137 named public figures**. This update added 22 face-centered public-domain portraits, with per-file sources and licenses in [the portrait manifest](static/portraits/manifest.json). The opening uses public-domain gallery portraits. The sample button runs a search from an attributed NASA portrait of Mae Jemison.

To add sources to the shipped index, install the indexing dependencies and build using the existing manifest plus the new records. Existing entries are reused when their URLs remain in the input manifest.

```sh
pip install -r requirements-dev.txt

# Refresh the shipped collection using its local portrait copies.
python create_db.py --remote-only --remote-manifest remote_faces.json --include-bundled --dedup-threshold 0.94

# Discover supplemental candidates for review and merge into your build manifest.
python fetch_faces.py --source celebrities --remote-manifest remote_candidates.json --discover-only --limit 12500
```

Use the same manifest for index and portrait metadata. The match API evaluates the full gallery to report its similarity percentile.

## Validate

```sh
python -m pytest -q
node --check static/main.js
```

See [the design system](DESIGN.md) for the studio’s visual direction.
