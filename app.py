"""Flask web server for PhotoCOPY Dual-Engine doppelgänger matching."""

from __future__ import annotations

import base64
import hashlib
import io
import logging
import os
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from itertools import zip_longest
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from dotenv import load_dotenv
from flask import Flask, Request, Response, abort, current_app, jsonify, render_template, request, send_from_directory, url_for
from PIL import Image, UnidentifiedImageError
from werkzeug.middleware.proxy_fix import ProxyFix

from face_utils import (
    DB_FOLDER,
    DB_STATIC_PATH,
    ENCODINGS_FILE,
    GENDERS_FILE,
    GENDER_LIST,
    HNSW_FILE,
    INDEX_FILE,
    FaceIndex,
    FacePipeline,
    GenderClassifier,
    cosine_to_percent,
    crop_portrait,
    detect_gender,
    extract_landmark_profile,
    legacy_distance_to_percent,
    load_gender_net,
    load_image_rgb,
    load_bundled_portraits,
    PORTRAIT_FOLDER,
    STANDARD_SFACE_WEIGHT,
)

load_dotenv()
# Gunicorn parallelizes requests. Keep each OpenCV inference within its CPU budget.
cv2.setNumThreads(max(1, int(os.environ.get("OPENCV_THREADS", "1"))))

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("photocopy")

CANONICAL_HOME = "https://photocopy-in.onrender.com/"
PORTRAIT_GROUPS = {"men": "Male", "women": "Female"}

THUMB_CACHE_MAX_ITEMS = max(32, int(os.environ.get("THUMB_CACHE_MAX_ITEMS", "160")))
THUMB_SIZE_THRESHOLD_BYTES = 220 * 1024
THUMB_MAX_DIM = 560

INDIAN_GALLERY_GROUPS = {
    "Wikimedia · Indian Cinema": "Hindi",
    "Wikimedia · Hindi Cinema": "Hindi",
    "Wikimedia · Kannada Cinema": "Kannada",
    "Wikimedia · Malayalam Cinema": "Malayalam",
    "Wikimedia · Tamil Cinema": "Tamil",
    "Wikimedia · Telugu Cinema": "Telugu",
    "Wikimedia · Indian Music": "Music",
    "Wikidata · Indian Cinema": "Indian Cinema",
    "Wikidata · Indian Stars": "Indian Cinema",
    "Hugging Face · Indian Stars": "Hindi",
    "Hugging Face · Bollywood Cinema": "Hindi",
}

_NON_PORTRAIT_KEYWORDS = ("painting", "sketch", "caricature", "statue", "poster", "logo")


class _BoundedLRUCache:
    """Thread-safe bounded in-memory LRU cache."""

    def __init__(self, max_items: int = THUMB_CACHE_MAX_ITEMS) -> None:
        self.max_items = max_items
        self._items: OrderedDict[str, Any] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> Any:
        with self._lock:
            val = self._items.get(key)
            if val is not None:
                self._items.move_to_end(key)
            return val

    def put(self, key: str, value: Any) -> None:
        with self._lock:
            self._items[key] = value
            self._items.move_to_end(key)
            while len(self._items) > self.max_items:
                self._items.popitem(last=False)


class _ThumbnailCache(_BoundedLRUCache):
    """Backwards-compatible thumbnail cache storing `(jpeg_bytes, etag)`."""

    def put(self, key: str, data: bytes, etag: str) -> None:  # type: ignore[override]
        super().put(key, (data, etag))


class UploadRequest(Request):
    """Use the bounded request body without spooling portraits to disk."""

    def _get_file_stream(self, total_content_length, content_type, filename=None, content_length=None):
        return io.BytesIO()


def _smart_crop_to_jpeg(
    source, pipeline_obj: FacePipeline, cache_size: int = THUMB_MAX_DIM,
    landmark_cache: _BoundedLRUCache | None = None, cache_key: str | None = None,
) -> tuple[bytes, str]:
    """Decode at bounded resolution, then frame the face in a 4:5 portrait."""
    rgb = load_image_rgb(source, max_dimension=800)
    det = pipeline_obj.detect_primary_face(rgb, allow_hog_fallback=False)
    if det is not None and landmark_cache is not None and cache_key is not None:
        landmarks = extract_landmark_profile(rgb, det[0])
        if landmarks:
            landmark_cache.put(cache_key, landmarks)
    portrait = crop_portrait(Image.fromarray(rgb), det[0] if det else None)
    portrait.thumbnail((cache_size, cache_size), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    portrait.save(buf, format="JPEG", quality=86, optimize=True)
    data = buf.getvalue()
    return data, hashlib.md5(data).hexdigest()


def _fetch_remote_bytes(target_url: str, timeout: float = 5.0, retries: int = 1) -> bytes:
    """Downloads remote portrait bytes with PhotoCOPY's polite User-Agent."""
    for attempt in range(retries + 1):
        req = urllib.request.Request(
            target_url,
            headers={"User-Agent": "PhotoCOPY/2.0 (https://github.com/murugnn/photo-copy-deployment)"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read(8 * 1024 * 1024)
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 502, 503, 504) and attempt < retries:
                time.sleep(0.4)
                continue
            raise
    return b""


def _portrait_version(source_url: str) -> str:
    return hashlib.sha256(source_url.encode("utf-8")).hexdigest()[:16]


def find_best_matches(
    image_source,
    face_index: FaceIndex | None,
    pipeline: FacePipeline,
    gender_net,
    net_lock: threading.Lock,
    db_folder: str,
    secret_mode: bool = False,
    top_k: int = 3,
    use_flip_tta: bool = True,
    context_out: dict[str, Any] | None = None,
    portrait_group: str | None = None,
) -> tuple[list[tuple[float, str]], str | None, str | None, int]:
    """
    Decodes uploaded image in memory, runs Dual-Engine extraction with Flip-TTA +
    lighting/padding/rotation/tilt recovery, classifies gender via ONNX + Embedding consensus,
    and returns `(matches_list, user_gender, error_message, http_status)`.
    """
    if face_index is None or len(face_index) == 0:
        return (
            [],
            None,
            "Face database is not indexed yet. Please run create_db.py first.",
            503,
        )

    try:
        image_rgb = load_image_rgb(image_source, max_dimension=800)
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        logger.info("Invalid image upload: %s", exc)
        return (
            [],
            None,
            "Could not read that image. Please upload a valid JPG, PNG, or WebP photo.",
            400,
        )

    extracted = pipeline.extract_features(
        image_rgb,
        use_flip_tta=use_flip_tta,
        try_rotations=True,
        num_jitters=1,
        enhance_lighting=True,
    )
    if extracted is None:
        return (
            [],
            None,
            "No human face found. Please upload a clear photo of a person — animals and non-human subjects aren't supported.",
            200,
        )

    dlib_vec, sface_vec, primary_box, _quality, yunet_row, oriented_rgb = extracted
    query_vec = face_index.encode_query(dlib_vec, sface_vec)
    if query_vec is None:
        return (
            [],
            None,
            "Could not extract enough facial detail from that photo.",
            200,
        )

    if portrait_group in GENDER_LIST:
        user_gender = portrait_group
    elif isinstance(gender_net, GenderClassifier):
        user_gender, _ = gender_net.classify_with_embedding(
            oriented_rgb,
            primary_box,
            yunet_row=yunet_row,
            query_vec=query_vec,
            gender_weights=face_index.gender_weights,
            gender_bias=face_index.gender_bias,
            flip_tta=True,
        )
    else:
        user_gender = detect_gender(
            gender_net,
            oriented_rgb,
            primary_box,
            net_lock=net_lock,
            yunet_row=yunet_row,
        )

    extract_diag = {}
    if hasattr(pipeline, "get_last_diagnostics"):
        raw_diag = pipeline.get_last_diagnostics()
        if isinstance(raw_diag, dict):
            extract_diag = raw_diag

    if context_out is not None:
        context_out.update(
            {
                "oriented_rgb": oriented_rgb,
                "primary_box": primary_box,
                "extract_diag": extract_diag,
                "query_vec": query_vec,
            }
        )

    if user_gender not in GENDER_LIST:
        if context_out is not None:
            context_out["error_code"] = "portrait_group_required"
        return (
            [], user_gender,
            "Portrait group unclear. Choose Men or Women under Portrait group and try again.",
            200,
        )

    target_group = user_gender
    if secret_mode:
        target_group = "Female" if user_gender == "Male" else "Male"
    similarities, _ = face_index._query_similarities(
        query_vec,
        neutral=secret_mode,
        sface_weight=None if secret_mode else STANDARD_SFACE_WEIGHT,
    )
    matches = face_index.matches_in_group(
        query_vec, target_group, db_folder=db_folder, gender_net=gender_net,
        pipeline=pipeline, net_lock=net_lock, top_k=top_k,
        diversity_threshold=0.72, similarities=similarities,
    )
    if not matches:
        return [], user_gender, "No matches in this collection. Try the other match mode.", 200
    if context_out is not None:
        context_out["cross_gender_applied"] = secret_mode
        context_out["match_group"] = "men" if target_group == "Male" else "women"
    return matches, user_gender, None, 200


def create_app(test_config: dict[str, Any] | None = None) -> Flask:
    """Application factory configuring Flask, preloaded Dual-Engine index, and routes."""
    app = Flask(__name__)
    app.request_class = UploadRequest
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)

    max_bytes = int(os.environ.get("MAX_UPLOAD_BYTES", str(16 * 1024 * 1024)))
    app.config.from_mapping(
        SECRET_KEY=os.environ.get("FLASK_SECRET_KEY") or os.urandom(32),
        MAX_CONTENT_LENGTH=max_bytes,
        MAX_FORM_PARTS=8,
        DB_FOLDER=DB_FOLDER,
        DB_STATIC_PATH=DB_STATIC_PATH,
        INDEX_FILE=INDEX_FILE,
        HNSW_FILE=HNSW_FILE,
        ENCODINGS_FILE=ENCODINGS_FILE,
        GENDERS_FILE=GENDERS_FILE,
        REMOTE_ONLY_DB=os.environ.get("REMOTE_ONLY_DB", "true").lower() == "true",
        USE_FLIP_TTA=os.environ.get("USE_FLIP_TTA", "true").lower() == "true",
    )
    if test_config:
        app.config.update(test_config)

    if "FACE_INDEX" in app.config:
        face_index = app.config["FACE_INDEX"]
    else:
        face_index = FaceIndex.load(
            index_path=app.config["INDEX_FILE"],
            encodings_path=app.config["ENCODINGS_FILE"],
            genders_path=app.config["GENDERS_FILE"],
            hnsw_path=app.config["HNSW_FILE"],
            db_folder=None if app.config["REMOTE_ONLY_DB"] else app.config["DB_FOLDER"],
            remote_only=bool(app.config["REMOTE_ONLY_DB"]),
            manifest_path=Path(__file__).with_name("remote_faces.json"),
        )

    pipeline = (
        app.config["FACE_PIPELINE"]
        if "FACE_PIPELINE" in app.config
        else FacePipeline()
    )
    gender_net = (
        app.config["GENDER_NET"]
        if "GENDER_NET" in app.config
        else load_gender_net()
    )

    app.extensions["face_index"] = face_index
    app.extensions["face_pipeline"] = pipeline
    app.extensions["gender_net"] = gender_net
    app.extensions["gender_lock"] = threading.Lock()
    app.extensions["thumb_cache"] = _ThumbnailCache(max_items=THUMB_CACHE_MAX_ITEMS)
    app.extensions["landmark_cache"] = _BoundedLRUCache(max_items=256)
    app.extensions["bundled_portraits"] = load_bundled_portraits()

    def _build_gallery_indices(
        idx: FaceIndex | None, bundled: dict[str, dict]
    ) -> list[int]:
        if idx is None or len(idx) == 0:
            return []
        seen_people: set[str] = set()
        indian_groups: dict[str, list[int]] = {}
        bundled_list: list[int] = []
        hf_celeb: list[int] = []
        hf_hollywood: list[int] = []
        other_named: list[int] = []

        order = sorted(range(len(idx)), key=lambda i: (
            not (idx.filenames[i] in bundled and i < len(idx.sources) and idx.sources[i] in INDIAN_GALLERY_GROUPS),
            -float(idx.quality_scores[i]),
        ))
        for i in order:
            name = idx.display_names[i].strip() if i < len(idx.display_names) else ""
            if not name:
                continue
            pkey = idx.person_keys[i] if i < len(idx.person_keys) else name.lower()
            if not pkey or pkey in seen_people:
                continue
            fname = idx.filenames[i]
            src = idx.sources[i] if i < len(idx.sources) else ""
            low = f"{name} {fname}".lower()
            if any(bad in low for bad in _NON_PORTRAIT_KEYWORDS):
                continue
            seen_people.add(pkey)
            if src in INDIAN_GALLERY_GROUPS:
                indian_groups.setdefault(INDIAN_GALLERY_GROUPS[src], []).append(i)
            elif fname in bundled:
                bundled_list.append(i)
            elif src == "Hugging Face · Celebrity Faces":
                hf_celeb.append(i)
            elif src == "Hugging Face · Hollywood Icons":
                hf_hollywood.append(i)
            else:
                other_named.append(i)

        indian_list = [
            i for group in zip_longest(*indian_groups.values()) for i in group if i is not None
        ]

        # Rotate through industries while keeping the existing 3:1 gallery mix.
        global_list: list[int] = []
        g_buckets = [hf_celeb, bundled_list, hf_hollywood, other_named]
        g_cursors = [0, 0, 0, 0]
        g_weights = [2, 1, 2, 2]
        while any(g_cursors[b] < len(g_buckets[b]) for b in range(len(g_buckets))):
            for b, w in enumerate(g_weights):
                for _ in range(w):
                    if g_cursors[b] < len(g_buckets[b]):
                        global_list.append(g_buckets[b][g_cursors[b]])
                        g_cursors[b] += 1

        merged: list[int] = []
        i_cur = 0
        g_cur = 0
        while i_cur < len(indian_list) or g_cur < len(global_list):
            for _ in range(3):
                if i_cur < len(indian_list):
                    merged.append(indian_list[i_cur])
                    i_cur += 1
            if g_cur < len(global_list):
                merged.append(global_list[g_cur])
                g_cur += 1
        return merged

    def _serialize_gallery_entry(idx: FaceIndex, bundled: dict[str, dict], entry_idx: int) -> dict[str, Any]:
        fname = idx.filenames[entry_idx]
        name = idx.display_names[entry_idx] if entry_idx < len(idx.display_names) else ""
        src = idx.sources[entry_idx] if entry_idx < len(idx.sources) else ""
        b_rec = bundled.get(fname)
        if fname.startswith(("http://", "https://")):
            share_url = url_for("serve_remote_face", entry_idx=entry_idx, v=_portrait_version(fname))
            img_url = share_url if b_rec or "wikimedia.org" in fname else fname
            source_url = b_rec["source_page"] if b_rec else fname
        else:
            img_url = url_for("serve_face", filename=fname)
            share_url = img_url
            source_url = None
        return {
            "id": entry_idx,
            "name": name or f"Portrait #{entry_idx}",
            "source": src,
            "image_url": img_url,
            "share_url": share_url,
            "source_url": source_url,
            "bundled": b_rec is not None,
            "indian": src in INDIAN_GALLERY_GROUPS,
        }

    app.extensions["gallery_indices"] = _build_gallery_indices(
        face_index, app.extensions["bundled_portraits"]
    )

    @app.after_request
    def apply_security_headers(response: Response) -> Response:
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault("Permissions-Policy", "camera=(self), microphone=(), geolocation=()")
        if response.mimetype == "text/html" and "Cache-Control" not in response.headers:
            response.headers["Cache-Control"] = "no-cache"
        return response

    @app.errorhandler(413)
    def payload_too_large(_err):
        limit_mb = app.config["MAX_CONTENT_LENGTH"] // (1024 * 1024)
        return (
            jsonify(
                {
                    "success": False,
                    "error": f"Uploaded image exceeds the {limit_mb}MB server limit.",
                }
            ),
            413,
        )

    @app.route("/")
    def home():
        idx: FaceIndex | None = current_app.extensions.get("face_index")
        bundled: dict[str, dict] = current_app.extensions.get("bundled_portraits", {})
        pool: list[int] = current_app.extensions.get("gallery_indices", [])
        faces_count = len(idx) if idx is not None else 0
        initial_gallery = (
            [_serialize_gallery_entry(idx, bundled, entry_idx) for entry_idx in pool[:32]]
            if idx is not None and pool
            else []
        )
        return render_template(
            "index.html",
            canonical_url=CANONICAL_HOME,
            faces_count=faces_count,
            people_count=idx.named_person_count if idx is not None else 0,
            upload_limit=current_app.config["MAX_CONTENT_LENGTH"],
            initial_gallery=initial_gallery,
        )

    @app.get("/robots.txt")
    def robots():
        return Response(f"User-agent: *\nAllow: /\nSitemap: {CANONICAL_HOME}sitemap.xml\n", mimetype="text/plain")

    @app.get("/sitemap.xml")
    def sitemap():
        return Response(
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
            f'  <url><loc>{CANONICAL_HOME}</loc></url>\n'
            '</urlset>\n',
            mimetype="application/xml",
        )

    @app.get("/portrait-credits")
    def portrait_credits():
        portraits = current_app.extensions["bundled_portraits"].values()
        records = sorted((record for record in portraits if record.get("wikidata_id")), key=lambda record: (
            record["industry"], record["name"].casefold(),
        ))
        return render_template("portrait_credits.html", records=records)

    @app.route("/gallery")
    def gallery_feed():
        idx: FaceIndex | None = current_app.extensions.get("face_index")
        if idx is None or len(idx) == 0:
            return jsonify({"items": [], "total": 0})
        bundled: dict[str, dict] = current_app.extensions.get("bundled_portraits", {})
        pool: list[int] = current_app.extensions.get("gallery_indices", [])

        query = (request.args.get("q") or "").strip().lower()
        offset = max(0, request.args.get("offset", default=0, type=int) or 0)
        limit = max(1, min(60, request.args.get("limit", default=24, type=int) or 24))

        if query:
            matching = [
                i for i in pool
                if query in idx.display_names[i].lower()
                or query in (idx.sources[i].lower() if i < len(idx.sources) else "")
                or any(query in alias.lower() for alias in bundled.get(idx.filenames[i], {}).get("aliases", ()))
            ]
        else:
            matching = pool

        page = matching[offset : offset + limit]
        items = [_serialize_gallery_entry(idx, bundled, i) for i in page]
        return jsonify({"items": items, "total": len(matching)})

    @app.route("/health")
    def health():
        idx: FaceIndex | None = current_app.extensions.get("face_index")
        pipeline_obj: FacePipeline = current_app.extensions["face_pipeline"]
        gender_obj = current_app.extensions.get("gender_net")
        ready = idx is not None and len(idx) > 0
        faces_indexed = len(idx) if idx is not None else 0
        remote_entries = idx.remote_count if idx is not None else 0
        payload = {
            "status": "ok" if ready else "degraded",
            "faces_indexed": faces_indexed,
            "named_people": idx.named_person_count if idx is not None else 0,
            "remote_entries": remote_entries,
            "local_entries": faces_indexed - remote_entries,
            "remote_only": bool(current_app.config.get("REMOTE_ONLY_DB", True)),
            "genders_cached": idx.cached_gender_count if idx is not None else 0,
            "engine_mode": idx.engine_mode if idx is not None else None,
            "ann_enabled": idx.ann_enabled if idx is not None else False,
            "yunet_loaded": pipeline_obj.has_yunet,
            "sface_loaded": pipeline_obj.has_sface,
            "gender_model": (
                "insightface_onnx"
                if isinstance(gender_obj, GenderClassifier) and gender_obj.has_onnx
                else ("caffe" if gender_obj is not None else None)
            ),
            "gender_model_loaded": gender_obj is not None,
        }
        return jsonify(payload), 200 if ready else 503

    @app.route("/face/<path:filename>")
    def serve_face(filename: str):
        idx: FaceIndex | None = current_app.extensions.get("face_index")
        if idx is None or filename not in idx.filename_set:
            abort(404)

        db_folder = os.path.abspath(current_app.config["DB_FOLDER"])
        full_path = os.path.join(db_folder, filename)
        if not os.path.isfile(full_path):
            abort(404)

        is_wide = False
        file_size = os.path.getsize(full_path)
        try:
            with Image.open(full_path) as probe:
                pw, ph = probe.size
                is_wide = pw > ph * 1.25
        except Exception:
            pass

        if not is_wide and file_size <= THUMB_SIZE_THRESHOLD_BYTES and not filename.lower().endswith(".gif"):
            resp = send_from_directory(db_folder, filename)
            resp.headers["Cache-Control"] = "public, max-age=604800"
            return resp

        cache: _ThumbnailCache = current_app.extensions["thumb_cache"]
        cached = cache.get(filename)
        if cached is None:
            try:
                data, etag = _smart_crop_to_jpeg(full_path, current_app.extensions["face_pipeline"])
                cache.put(filename, data, etag)
            except Exception:
                resp = send_from_directory(db_folder, filename)
                resp.headers["Cache-Control"] = "public, max-age=604800"
                return resp
        else:
            data, etag = cached

        return _thumbnail_response(data, etag)

    @app.route("/face-remote/<int:entry_idx>")
    def serve_remote_face(entry_idx: int):
        """CORS-safe proxy strictly allowlisted to remote URLs indexed in FaceIndex."""
        idx: FaceIndex | None = current_app.extensions.get("face_index")
        if idx is None or entry_idx < 0 or entry_idx >= len(idx):
            abort(404)
        target_url = idx.filenames[entry_idx]
        if not target_url.startswith(("http://", "https://")):
            abort(404)
        version = request.args.get("v")
        if version is not None and version != _portrait_version(target_url):
            abort(404)
        max_age = 604800 if version else 0

        bundled = current_app.extensions["bundled_portraits"].get(target_url)
        if bundled is not None:
            return send_from_directory(PORTRAIT_FOLDER, bundled["file"], max_age=max_age)

        cache: _ThumbnailCache = current_app.extensions["thumb_cache"]
        cached = cache.get(target_url)
        if cached is not None:
            return _thumbnail_response(*cached, max_age=max_age)

        try:
            raw_bytes = _fetch_remote_bytes(target_url, timeout=4.0, retries=0)
            data, etag = _smart_crop_to_jpeg(
                io.BytesIO(raw_bytes), current_app.extensions["face_pipeline"],
                landmark_cache=current_app.extensions["landmark_cache"], cache_key=target_url,
            )
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            logger.info("Remote portrait unavailable for index %d: %s", entry_idx, exc)
            abort(502)
        cache.put(target_url, data, etag)
        return _thumbnail_response(data, etag, max_age=max_age)

    def _thumbnail_response(data: bytes, etag: str, max_age: int = 604800) -> Response:
        response = Response(data, mimetype="image/jpeg")
        response.set_etag(etag)
        response.cache_control.public = True
        response.cache_control.max_age = max_age
        return response.make_conditional(request)

    @app.route("/find-match", methods=["POST"])
    def find_match_endpoint():
        file = request.files.get("file")
        if not file or not file.filename:
            return jsonify({"success": False, "error": "Choose a photo to start matching."}), 400

        t0 = time.perf_counter()
        is_cross_gender = (
            request.form.get("cross_gender", "").lower() == "true"
            or request.form.get("secret_mode", "").lower() == "true"
        )
        portrait_group = request.form.get("portrait_group", "auto").strip().lower()
        if portrait_group != "auto" and portrait_group not in PORTRAIT_GROUPS:
            return jsonify({"success": False, "error": "Choose Automatic, Men, or Women."}), 400
        req_top_k = request.form.get("top_k", default=3, type=int)
        top_k = max(1, min(12, req_top_k if req_top_k is not None else 3))
        idx: FaceIndex | None = current_app.extensions.get("face_index")
        pipeline_obj: FacePipeline = current_app.extensions["face_pipeline"]
        net = current_app.extensions.get("gender_net")
        net_lock: threading.Lock = current_app.extensions["gender_lock"]
        match_ctx: dict[str, Any] = {}

        matches, user_gender, error, status_code = find_best_matches(
            image_source=file.stream,
            face_index=idx,
            pipeline=pipeline_obj,
            gender_net=net,
            net_lock=net_lock,
            db_folder=current_app.config["DB_FOLDER"],
            secret_mode=is_cross_gender,
            top_k=top_k,
            use_flip_tta=bool(current_app.config.get("USE_FLIP_TTA", True)),
            context_out=match_ctx,
            portrait_group=PORTRAIT_GROUPS.get(portrait_group),
        )

        if error:
            failure = {"success": False, "error": error}
            if error_code := match_ctx.get("error_code"):
                failure["error_code"] = error_code
            return jsonify(failure), status_code

        oriented_rgb = match_ctx.get("oriented_rgb")
        primary_box = match_ctx.get("primary_box")
        extract_diag = match_ctx.get("extract_diag") or {}
        query_vec = match_ctx.get("query_vec")

        cross_gender_applied = bool(match_ctx.get("cross_gender_applied", False))
        bundled_portraits = current_app.extensions["bundled_portraits"]
        landmark_cache: _BoundedLRUCache = current_app.extensions["landmark_cache"]
        user_profile = None
        preview = None
        if oriented_rgb is not None and primary_box is not None:
            portrait = crop_portrait(Image.fromarray(oriented_rgb), primary_box)
            portrait.thumbnail((400, 500), Image.Resampling.LANCZOS)
            preview_buffer = io.BytesIO()
            portrait.save(preview_buffer, format="JPEG", quality=84)
            preview = base64.b64encode(preview_buffer.getvalue()).decode("ascii")
            user_profile = extract_landmark_profile(oriented_rgb, primary_box)

        # Rank results from the index without waiting for portrait hosts.
        # The image proxy records landmarks when it serves a remote portrait.
        cand_profiles: dict[str, Any] = {}
        db_folder = os.path.abspath(current_app.config["DB_FOLDER"])
        if user_profile is not None:
            for _, fname in matches:
                profile = bundled_portraits.get(fname, {}).get("landmarks") or landmark_cache.get(fname)
                if profile is None and not fname.startswith(("http://", "https://")):
                    try:
                        c_rgb = load_image_rgb(os.path.join(db_folder, fname), max_dimension=560)
                        c_det = pipeline_obj.detect_primary_face(c_rgb, allow_hog_fallback=False)
                        if c_det:
                            profile = extract_landmark_profile(c_rgb, c_det[0])
                            if profile:
                                landmark_cache.put(fname, profile)
                    except (OSError, ValueError, Image.DecompressionBombError, cv2.error):
                        pass
                if profile:
                    cand_profiles[fname] = profile

        use_legacy_pct = idx is not None and idx.engine_mode == "dlib_legacy"
        top_matches = []
        for rank_idx, (score_val, fname) in enumerate(matches, start=1):
            pct = (
                legacy_distance_to_percent(score_val)
                if use_legacy_pct
                else cosine_to_percent(score_val, cross_gender=cross_gender_applied)
            )
            entry_idx, display_name, source_name = idx.get_metadata(fname)
            original_url = None
            source_url = None
            bundled = bundled_portraits.get(fname)
            if fname.startswith(("http://", "https://")):
                original_url = fname
                source_url = bundled["source_page"] if bundled else fname
                share_url = url_for("serve_remote_face", entry_idx=entry_idx, v=_portrait_version(fname))
                img_url = share_url if bundled or "wikimedia.org" in fname else fname
            else:
                img_url = url_for("serve_face", filename=fname)
                share_url = img_url

            explanation = idx.explain_match(
                filename=fname,
                match_percent=pct,
                rank=rank_idx,
                user_profile=user_profile,
                cand_profile=cand_profiles.get(fname),
                extract_diag=extract_diag,
            )
            branches = (
                idx.branch_similarities(query_vec, fname)
                if (query_vec is not None and not use_legacy_pct)
                else None
            )
            score_breakdown: dict[str, Any] = {
                "combined_cosine": round(float(score_val), 4),
                "mode": "cross_gender" if cross_gender_applied else "standard",
                "formula": (
                    "Gender-neutral cosine across centered facial features"
                    if cross_gender_applied
                    else f"{1.0 - STANDARD_SFACE_WEIGHT:.2f} × Facial geometry + {STANDARD_SFACE_WEIGHT:.2f} × Deep features"
                ),
            }
            if branches:
                score_breakdown.update(branches)

            top_matches.append(
                {
                    "entry_id": entry_idx,
                    "matched_image_url": img_url,
                    "share_image_url": share_url,
                    "original_image_url": original_url,
                    "source_url": source_url,
                    "portrait_credit": {
                        "artist": bundled["artist"],
                        "license": bundled["license"],
                        "url": url_for("portrait_credits", _anchor=bundled["wikidata_id"].lower()),
                    } if bundled and bundled.get("wikidata_id") else None,
                    "display_name": display_name,
                    "source": source_name,
                    "match_score": round(float(score_val), 6),
                    "match_percent": pct,
                    "score_breakdown": score_breakdown,
                    "reason_summary": explanation["reason_summary"],
                    "match_reasons": explanation["match_reasons"],
                    "difference_note": explanation["difference_note"],
                    "photo_note": explanation["photo_note"],
                }
            )

        best = top_matches[0]
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        response = jsonify(
            {
                "success": True,
                "matched_image_url": best["matched_image_url"],
                "share_image_url": best["share_image_url"],
                "original_image_url": best["original_image_url"],
                "source_url": best["source_url"],
                "preview_jpeg_base64": preview,
                "multiple_faces": bool(extract_diag.get("multiple_faces")),
                "matched_name": best["display_name"],
                "matched_source": best["source"],
                "match_score": best["match_score"],
                "match_percent": best["match_percent"],
                "score_breakdown": best["score_breakdown"],
                "user_landmark_profile": (
                    {k: list(v) for k, v in user_profile.items()} if user_profile else None
                ),
                "reason_summary": best["reason_summary"],
                "match_reasons": best["match_reasons"],
                "difference_note": best["difference_note"],
                "photo_note": best["photo_note"],
                "top_matches": top_matches,
                "user_gender": user_gender,
                "cross_gender": is_cross_gender,
                "cross_gender_applied": cross_gender_applied,
                "match_group": match_ctx["match_group"],
                "secret_mode": is_cross_gender,
                "engine_mode": idx.engine_mode if idx is not None else "dual",
                "latency_ms": latency_ms,
            }
        )
        response.cache_control.no_store = True
        return response

    @app.route("/match-landmarks", methods=["POST"])
    def match_landmarks_endpoint():
        """Resolves exact 68-point facial region comparison on demand without blocking /find-match."""
        idx: FaceIndex | None = current_app.extensions.get("face_index")
        if idx is None or len(idx) == 0:
            return jsonify({"success": False, "error": "Archive unavailable."}), 503

        payload = request.get_json(silent=True) or {}
        entry_id = payload.get("entry_id")
        if not isinstance(entry_id, int) or entry_id < 0 or entry_id >= len(idx):
            return jsonify({"success": False, "error": "Invalid celebrity entry."}), 404

        raw_user_prof = payload.get("user_profile")
        user_prof: dict[str, tuple[float, ...]] | None = None
        if isinstance(raw_user_prof, dict):
            parsed: dict[str, tuple[float, ...]] = {}
            for key in ("eye_brow", "jaw_shape", "nose_mid", "mouth_lower"):
                vals = raw_user_prof.get(key)
                if isinstance(vals, list) and vals and all(isinstance(v, (int, float)) for v in vals):
                    parsed[key] = tuple(float(v) for v in vals)
            if parsed:
                user_prof = parsed

        fname = idx.filenames[entry_id]
        bundled = current_app.extensions["bundled_portraits"].get(fname)
        landmark_cache: _BoundedLRUCache = current_app.extensions["landmark_cache"]
        cand_prof = (bundled or {}).get("landmarks") or landmark_cache.get(fname)

        if cand_prof is None and user_prof is not None:
            pipeline_obj: FacePipeline = current_app.extensions["face_pipeline"]
            try:
                if fname.startswith(("http://", "https://")):
                    raw_bytes = _fetch_remote_bytes(fname, timeout=4.0, retries=0)
                    c_rgb = load_image_rgb(io.BytesIO(raw_bytes), max_dimension=640)
                else:
                    c_rgb = load_image_rgb(
                        os.path.join(os.path.abspath(current_app.config["DB_FOLDER"]), fname),
                        max_dimension=640,
                    )
                c_det = pipeline_obj.detect_primary_face(c_rgb, allow_hog_fallback=False)
                if c_det is not None:
                    cand_prof = extract_landmark_profile(c_rgb, c_det[0])
                    if cand_prof:
                        landmark_cache.put(fname, cand_prof)
            except (OSError, ValueError, Image.DecompressionBombError, cv2.error):
                pass

        match_percent = payload.get("match_percent", 0)
        rank = payload.get("rank", 1)
        expl = idx.explain_match(
            filename=fname,
            match_percent=match_percent,
            rank=int(rank) if isinstance(rank, int) and rank >= 1 else 1,
            user_profile=user_prof,
            cand_profile=cand_prof,
        )
        return jsonify({"success": True, "has_landmarks": cand_prof is not None, **expl})

    return app


app = create_app()

if __name__ == "__main__":
    debug_enabled = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    port = int(os.environ.get("PORT", "5000"))
    app.run(debug=debug_enabled, host="0.0.0.0", port=port)
