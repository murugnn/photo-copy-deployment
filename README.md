# Photocopy

[Open PhotoCOPY](https://photocopy-in.onrender.com/)

Find your closest celebrity lookalike from a portrait upload or webcam capture across **10,489** indexed portraits (**6,769** named public figures), compare the top **10** matches in a light-theme 3D Spiral, explore facial feature resemblances, and download a shareable comparison poster.

Built by [S Murugan](https://murugnn.vercel.app/) with Team WithoutCHAYA · [Buy me a coffee](https://buymeacoffee.com/murugnn9d)

## Run locally

Use Python 3.10, Git, CMake, and a C++ compiler for the `dlib` dependency.

```sh
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
gunicorn --bind 0.0.0.0:5000 --workers=1 --threads=4 --timeout=60 --preload app:app
```

Open http://localhost:5000. Camera capture works over localhost and HTTPS. `GET /health` reports the loaded Dual-Engine index and models.

## Deploy directly from GitHub on Render (Free plan)

Render builds directly from your GitHub repository on every push via [`Dockerfile`](Dockerfile) and [`render.yaml`](render.yaml)—no manual Docker Hub push needed. The container binds dynamically to `${PORT:-5000}`, exposes `GET /health`, limits `MALLOC_ARENA_MAX=2` and caches to fit inside 512 MB RAM, and excludes unbundled local assets via `.dockerignore`.

Deploy via Render Blueprint: `https://dashboard.render.com/blueprint/new?repo=https://github.com/murugnn/photo-copy-deployment`

Local container check:
```sh
docker build -t photocopy .
docker run --rm -p 5000:5000 photocopy
```

Defaults load the shipped Dual-Engine index (`face_index.npz`) and ONNX models with `REMOTE_ONLY_DB=true`. See [`.env.example`](.env.example) for upload size, port, OpenCV threads, and local folder options.

## Matching pipeline

1. Browsers downsize large uploads up to an `800px` long edge cleanly in memory; the server decodes EXIF orientation and bounds compressed and uncompressed dimensions.
2. YuNet detects the primary face and keeps its coordinates aligned through flip, tilt, and lighting adjustments. Standard search weights aligned SFace cosine at 60% and dlib cosine at 40%. A usable single model can complete the search when the other branch fails.
3. The ranker automatically selects one collection and returns up to `10` different people. For ambiguous photos, it tries a second crop and checks nearby indexed portraits before asking for a clearer upload. Portraits with conflicting collection labels are excluded from matching. Search uses indexed portraits without waiting on image hosts.
4. The shown resemblance score compares the ranking cosine with gallery reference curves for the match mode and feature model. **74%** is the median shortlisted comparison and **86%** is the shortlist's 90th percentile in the reference set. Each curve uses 512 named query portraits, samples both collections, and excludes each query person's own photos. The cosine determines ranking. Feature percentages independently compare measured facial proportions.
5. User photos are processed purely in memory and never saved to disk. Comparison posters are rendered on demand in the browser.

## Rebuild or expand the portrait archive

The Indian collection bundles 337 licensed portraits from Hindi, Tamil, Telugu, Malayalam, Kannada, Bengali, and Marathi cinema and Indian music. Each record credits the source and license in the [portrait manifest](static/portraits/india/manifest.json) and on the app’s Photo credits page. PhotoCOPY serves the crops locally and uses precomputed facial landmarks for the match breakdown.

```sh
pip install -r requirements-dev.txt
python create_db.py --remote-only --remote-manifest remote_faces.json --include-bundled --dedup-threshold 0.94
python calibrate_scores.py
```

The score calibration is tied to the indexed portraits and source labels. An older or custom archive can use the linear cosine scale until its reference curves are generated.

## Validate

```sh
for f in static/js/*.js static/js/spiral/*.js; do node --check "$f"; done
python -m py_compile app.py face_utils.py
python -m pytest -q
```

See [`DESIGN.md`](DESIGN.md) for the UI architecture and visual system.
