"""Scalable Dual-Engine Fusion database indexer, ONNX+Embedding gender consensus, deduplicator, and HNSW builder."""

from __future__ import annotations

import argparse
import io
import json
import os
import queue
import random
import shutil
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool, cpu_count, freeze_support

try:
    import httpx
except ImportError:  # pragma: no cover
    httpx = None

import cv2
import numpy as np
from PIL import Image, ImageOps

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable=None, **_kwargs):
        return iterable

from face_utils import (
    ANN_THRESHOLD_COUNT,
    DB_FOLDER,
    DEFAULT_W_DLIB,
    DEFAULT_W_SFACE,
    ENCODINGS_FILE,
    GENDERS_FILE,
    HNSW_FILE,
    INDEX_FILE,
    PORTRAIT_FOLDER,
    SUPPORTED_IMAGE_EXTENSIONS,
    FacePipeline,
    GenderClassifier,
    deduplicate_vectors,
    fit_embedding_gender_probe,
    fuse_embeddings,
    hnswlib,
    load_bundled_portraits,
    load_image_rgb,
    person_key,
)

_WORKER_DB_FOLDER = DB_FOLDER
_WORKER_PIPELINE: FacePipeline | None = None
_WORKER_GENDER_CLF: GenderClassifier | None = None
_WORKER_MIN_FACE_PX = 36


def _init_worker(db_folder: str, min_face_px: int) -> None:
    global _WORKER_DB_FOLDER, _WORKER_PIPELINE, _WORKER_GENDER_CLF, _WORKER_MIN_FACE_PX
    cv2.setNumThreads(1)
    _WORKER_DB_FOLDER = db_folder
    _WORKER_MIN_FACE_PX = min_face_px
    _WORKER_PIPELINE = FacePipeline()
    _WORKER_GENDER_CLF = GenderClassifier()


def _download_bytes_urllib(url: str, timeout: float = 8.0) -> bytes:
    for attempt in range(2):
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "PhotoCOPY-Indexer/2.0 (https://github.com/murugnn/photo-copy-deployment)"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read(8 * 1024 * 1024)
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 502, 503, 504) and attempt == 0:
                time.sleep(0.9)
                continue
            return b""
        except Exception:
            if attempt == 0:
                time.sleep(0.3)
                continue
            return b""
    return b""


def _iter_prefetched_tasks(
    tasks: list[tuple[str, np.ndarray | None]],
    cdn_workers: int = 36,
    wiki_workers: int = 6,
    bundled: dict | None = None,
):
    """
    Streams `(filename, cached_dlib, raw_bytes)` for remote URLs using connection-pooled
    async prefetch threads so CPU workers stay 100% busy without TLS handshake stalls.
    """
    local_tasks = [t for t in tasks if not t[0].startswith(("http://", "https://"))]
    for lt in local_tasks:
        yield lt

    remote_tasks = []
    for url, cached in tasks:
        if not url.startswith(("http://", "https://")):
            continue
        record = bundled.get(url) if bundled else None
        if record is not None and (PORTRAIT_FOLDER / record["file"]).is_file():
            yield url, cached, (PORTRAIT_FOLDER / record["file"]).read_bytes()
        else:
            remote_tasks.append((url, cached))
    if not remote_tasks:
        return

    cdn_tasks = [t for t in remote_tasks if "wikimedia.org" not in t[0]]
    wiki_tasks = [t for t in remote_tasks if "wikimedia.org" in t[0]]
    out_q: queue.Queue[tuple[str, np.ndarray | None, bytes] | None] = queue.Queue(maxsize=128)
    cdn_sem = threading.Semaphore(max(64, cdn_workers * 2))
    wiki_sem = threading.Semaphore(max(16, wiki_workers * 3))

    def _producer() -> None:
        client = None
        if httpx is not None:
            client = httpx.Client(
                timeout=8.0,
                follow_redirects=True,
                limits=httpx.Limits(
                    max_connections=cdn_workers + wiki_workers + 12,
                    max_keepalive_connections=cdn_workers + wiki_workers,
                ),
                headers={"User-Agent": "PhotoCOPY-Indexer/2.0 (https://github.com/murugnn/photo-copy-deployment)"},
            )

        def _fetch_one(task_item: tuple[str, np.ndarray | None], sem: threading.Semaphore, polite: float) -> None:
            url, cached = task_item
            data = b""
            try:
                if polite > 0:
                    time.sleep(polite)
                if client is not None:
                    for attempt in range(2):
                        try:
                            with client.stream("GET", url) as resp:
                                status = resp.status_code
                                if status == 200:
                                    buffer = bytearray()
                                    for chunk in resp.iter_bytes(65536):
                                        buffer.extend(chunk)
                                        if len(buffer) > 8 * 1024 * 1024:
                                            break
                                    if len(buffer) <= 8 * 1024 * 1024:
                                        data = bytes(buffer)
                                    break
                            if status in (429, 502, 503, 504) and attempt == 0:
                                time.sleep(0.9)
                                continue
                            break
                        except Exception:
                            if attempt == 0:
                                time.sleep(0.25)
                                continue
                            break
                else:
                    data = _download_bytes_urllib(url)
            finally:
                out_q.put((url, cached, data))
                sem.release()

        try:
            with ThreadPoolExecutor(max_workers=cdn_workers) as cdn_pool, ThreadPoolExecutor(
                max_workers=wiki_workers
            ) as wiki_pool:
                # Interleave submissions cleanly without hoarding megabytes in queued futures
                ci, wi = 0, 0
                nc, nw = len(cdn_tasks), len(wiki_tasks)
                futs = []
                while ci < nc or wi < nw:
                    if ci < nc:
                        cdn_sem.acquire()
                        futs.append(cdn_pool.submit(_fetch_one, cdn_tasks[ci], cdn_sem, 0.0))
                        ci += 1
                    if wi < nw and (ci % 2 == 0 or ci >= nc):
                        wiki_sem.acquire()
                        futs.append(wiki_pool.submit(_fetch_one, wiki_tasks[wi], wiki_sem, 0.02))
                        wi += 1
                for f in futs:
                    f.result()
        finally:
            if client is not None:
                client.close()
            out_q.put(None)

    prod_thread = threading.Thread(target=_producer, daemon=True)
    prod_thread.start()
    while True:
        item = out_q.get()
        if item is None:
            break
        yield item
    prod_thread.join(timeout=2.0)


def _process_image(task: tuple[str, np.ndarray | None] | tuple[str, np.ndarray | None, bytes]):
    """
    Extracts (target_id, dlib_128, sface_128, p_male_vis, quality_score) or None.
    Supports both local filenames inside `_WORKER_DB_FOLDER`, `http(s)://` URLs,
    and prefetched 3-tuples `(url, cached_dlib, raw_bytes)`.
    """
    if len(task) == 3:
        filename, cached_dlib, prefetched_bytes = task
    else:
        filename, cached_dlib = task
        prefetched_bytes = None
    is_remote = filename.startswith(("http://", "https://"))
    try:
        if is_remote:
            if prefetched_bytes is not None:
                raw_bytes = prefetched_bytes
            else:
                raw_bytes = _download_bytes_urllib(filename, timeout=12.0)
            if not raw_bytes:
                return None
            image_rgb = load_image_rgb(io.BytesIO(raw_bytes), max_dimension=800)
            ih, iw = image_rgb.shape[:2]
            if min(ih, iw) < 150:
                return None
        else:
            full_path = os.path.join(_WORKER_DB_FOLDER, filename)
            image_rgb = load_image_rgb(full_path, max_dimension=800)

        res = _WORKER_PIPELINE.extract_features(
            image_rgb,
            use_flip_tta=False,
            min_box_size=_WORKER_MIN_FACE_PX,
            compute_dlib=(cached_dlib is None),
            allow_hog_fallback=False,
        )
        if res is None:
            return None
        dlib_vec, sface_vec, face_box, quality, yunet_row, oriented_rgb = res
        if dlib_vec is None:
            dlib_vec = cached_dlib
        if dlib_vec is None or sface_vec is None:
            return None

        # Reject wide multi-person group photos for remote portrait imports
        if is_remote and _WORKER_PIPELINE.has_yunet:
            oh, ow = oriented_rgb.shape[:2]
            yunet = _WORKER_PIPELINE._get_yunet()
            if yunet is not None:
                yunet.setInputSize((ow, oh))
                _, faces = yunet.detect(cv2.cvtColor(oriented_rgb, cv2.COLOR_RGB2BGR))
                if faces is not None and len(faces) > 1:
                    areas = sorted(
                        (float(r[2] * r[3]) for r in faces if r[2] >= 28 and r[3] >= 28 and r[14] >= 0.55),
                        reverse=True,
                    )
                    if len(areas) >= 2 and areas[1] > areas[0] * 0.42:
                        return None

        p_vis = _WORKER_GENDER_CLF.predict_male_prob(
            oriented_rgb, face_box, yunet_row=yunet_row, flip_tta=True
        )
        return (filename, dlib_vec, sface_vec, float(p_vis) if p_vis is not None else 0.5, quality)
    except Exception:
        return None


def _refresh_gender_only(filename: str) -> tuple[str, float]:
    """Fast visual gender re-scoring using InsightFace ONNX on an existing DB image."""
    try:
        if filename.startswith(("http://", "https://")):
            req = urllib.request.Request(
                filename,
                headers={"User-Agent": "PhotoCOPY-Indexer/2.0 (https://github.com/murugnn/photo-copy-deployment)"},
            )
            with urllib.request.urlopen(req, timeout=12.0) as resp:
                image_rgb = load_image_rgb(io.BytesIO(resp.read(8 * 1024 * 1024)), max_dimension=800)
        else:
            full_path = os.path.join(_WORKER_DB_FOLDER, filename)
            image_rgb = load_image_rgb(full_path, max_dimension=800)
        det = _WORKER_PIPELINE.detect_primary_face(
            image_rgb, min_box_size=_WORKER_MIN_FACE_PX, allow_hog_fallback=False
        )
        if det is None:
            return filename, 0.5
        face_box, yunet_row, _ = det
        p_vis = _WORKER_GENDER_CLF.predict_male_prob(
            image_rgb, face_box, yunet_row=yunet_row, flip_tta=True
        )
        return filename, float(p_vis) if p_vis is not None else 0.5
    except Exception:
        return filename, 0.5


def _atomic_save_npz(path: str, **arrays) -> None:
    tmp_path = f"{path}.tmp.{os.getpid()}.npz"
    np.savez_compressed(tmp_path, **arrays)
    os.replace(tmp_path, path)


def _atomic_save_npy(path: str, payload: dict) -> None:
    tmp_path = f"{path}.tmp.{os.getpid()}.npy"
    np.save(tmp_path, payload)
    os.replace(tmp_path, path)


def _consensus_gender_label(p_vis: float, p_emb: float | None) -> str:
    """
    Applies strict dual-model consensus so cross-gender pools stay ~99.8% pure.
    Ambiguous or disagreeing images become 'Unknown' (still eligible for normal search).
    """
    if p_emb is None:
        if p_vis >= 0.85:
            return "Male"
        if p_vis <= 0.15:
            return "Female"
        return "Unknown"

    if (p_vis >= 0.80 and p_emb >= 0.55) or (p_vis >= 0.92 and p_emb >= 0.42):
        return "Male"
    if (p_vis <= 0.20 and p_emb <= 0.45) or (p_vis <= 0.08 and p_emb <= 0.58):
        return "Female"
    return "Unknown"


def ingest_folder(src_folder: str, db_folder: str) -> int:
    """Safely imports new images from `src_folder` into `db_folder` without collisions."""
    if not os.path.isdir(src_folder):
        raise FileNotFoundError(f"Source folder '{src_folder}' does not exist.")
    os.makedirs(db_folder, exist_ok=True)
    existing = set(os.listdir(db_folder))
    copied = 0
    for root, _, files in os.walk(src_folder):
        for fname in sorted(files):
            if not fname.lower().endswith(SUPPORTED_IMAGE_EXTENSIONS):
                continue
            target_name = fname
            stem, ext = os.path.splitext(fname)
            counter = 1
            while target_name in existing:
                target_name = f"{stem}_{counter}{ext}"
                counter += 1
            shutil.copy2(os.path.join(root, fname), os.path.join(db_folder, target_name))
            existing.add(target_name)
            copied += 1
    print(f"Imported {copied} new images from '{src_folder}' into '{db_folder}'.")
    return copied


def optimize_local_storage(
    db_folder: str = DB_FOLDER,
    max_dim: int = 560,
    size_threshold_bytes: int = 220 * 1024,
) -> tuple[int, int]:
    """Re-encodes oversized local DB images (>220KB) to compact 560px JPEGs in place."""
    if not os.path.isdir(db_folder):
        return 0, 0
    optimized = 0
    bytes_saved = 0
    for fname in sorted(os.listdir(db_folder)):
        full_path = os.path.join(db_folder, fname)
        if not os.path.isfile(full_path) or fname.lower().endswith(".gif"):
            continue
        old_size = os.path.getsize(full_path)
        if old_size <= size_threshold_bytes:
            continue
        try:
            with Image.open(full_path) as img:
                img = ImageOps.exif_transpose(img)
                if img.mode == "P" and "transparency" in img.info:
                    img = img.convert("RGBA")
                if img.mode != "RGB":
                    img = img.convert("RGB")
                resampling = getattr(Image, "Resampling", Image).LANCZOS
                img.thumbnail((max_dim, max_dim), resampling)
                tmp_out = f"{full_path}.tmp.jpg"
                img.save(tmp_out, format="JPEG", quality=88, optimize=True)
            new_size = os.path.getsize(tmp_out)
            if new_size < old_size:
                os.replace(tmp_out, full_path)
                optimized += 1
                bytes_saved += old_size - new_size
            else:
                os.remove(tmp_out)
        except Exception:
            continue
    print(f"Storage optimization: shrunk {optimized} files, freed {bytes_saved / (1024 * 1024):.1f} MB.")
    return optimized, bytes_saved


def _load_manifest_metadata(remote_manifest: str | None) -> tuple[dict[str, tuple[str, str]], dict[str, str]]:
    """Loads URL -> (display_name, source) and optional verified gender mappings."""
    meta: dict[str, tuple[str, str]] = {}
    meta_genders: dict[str, str] = {}
    if not remote_manifest or not os.path.exists(remote_manifest):
        return meta, meta_genders
    with open(remote_manifest, "r", encoding="utf-8") as fh:
        raw_items = json.load(fh)
    for item in raw_items:
        if isinstance(item, str):
            url = item.strip()
            name, source, gender = "", "", ""
        elif isinstance(item, dict):
            url = str(item.get("url", "")).strip()
            name = str(item.get("name", "")).strip()
            source = str(item.get("source", "")).strip()
            gender = str(item.get("gender", "")).strip()
        else:
            continue
        if url.startswith(("http://", "https://")):
            meta[url] = (name, source)
            if gender in ("Male", "Female"):
                meta_genders[url] = gender
    return meta, meta_genders


def build_index(
    db_folder: str = DB_FOLDER,
    index_file: str = INDEX_FILE,
    hnsw_file: str = HNSW_FILE,
    legacy_encodings_file: str = ENCODINGS_FILE,
    legacy_genders_file: str = GENDERS_FILE,
    workers: int | None = None,
    min_face_px: int = 36,
    dedup_threshold: float = 0.90,
    build_ann: bool = False,
    refresh_genders: bool = False,
    remote_manifest: str | None = None,
    remote_only: bool = False,
    save_verified_manifest: str | None = None,
    include_bundled: bool = False,
) -> None:
    """Builds or updates `face_index.npz` with Dual-Engine embeddings and consensus genders."""
    if not remote_only and not os.path.exists(db_folder) and not remote_manifest and not include_bundled:
        print(f"Error: Database folder '{db_folder}' not found.")
        return

    start_time = time.time()
    all_files: set[str] = set()
    if not remote_only and os.path.exists(db_folder):
        all_files = {
            f
            for f in os.listdir(db_folder)
            if os.path.isfile(os.path.join(db_folder, f))
            and f.lower().endswith(SUPPORTED_IMAGE_EXTENSIONS)
        }
    manifest_meta, manifest_genders = _load_manifest_metadata(remote_manifest)
    bundled = load_bundled_portraits()
    if include_bundled:
        manifest_meta.update({url: (record["name"], record["source"]) for url, record in bundled.items()})
    all_files.update(manifest_meta.keys())
    print(f"Found {len(all_files)} supported targets (remote_only={remote_only}).")

    existing_records: dict[str, tuple[np.ndarray, np.ndarray, float | None, float]] = {}
    existing_meta: dict[str, tuple[str, str]] = {}
    if os.path.exists(index_file):
        with np.load(index_file, allow_pickle=False) as raw:
            files_arr = raw["filenames"]
            names_arr = raw["display_names"] if "display_names" in raw else [""] * len(files_arr)
            srcs_arr = raw["sources"] if "sources" in raw else [""] * len(files_arr)
            dl_arr = raw["dlib_encodings"]
            sf_arr = raw["sface_encodings"]
            qual_arr = (
                raw["quality_scores"]
                if "quality_scores" in raw
                else np.ones(len(files_arr), dtype=np.float32)
            )
            prob_arr = (
                raw["vis_male_probs"]
                if "vis_male_probs" in raw
                else [None] * len(files_arr)
            )
            for fname, dname, sname, dl, sf, prob, qual in zip(
                files_arr, names_arr, srcs_arr, dl_arr, sf_arr, prob_arr, qual_arr
            ):
                key = str(fname)
                if key in all_files:
                    existing_records[key] = (
                        np.asarray(dl, dtype=np.float32),
                        np.asarray(sf, dtype=np.float32),
                        None if (refresh_genders or prob is None) else float(prob),
                        float(qual),
                    )
                    existing_meta[key] = (str(dname), str(sname))
        print(f"Loaded {len(existing_records)} existing dual-engine entries.")

    legacy_dl: dict[str, np.ndarray] = {}
    if not remote_only and legacy_encodings_file and os.path.exists(legacy_encodings_file):
        raw_dl = np.load(legacy_encodings_file, allow_pickle=True).item()
        if isinstance(raw_dl, dict):
            for k, v in raw_dl.items():
                arr = np.asarray(v, dtype=np.float32)
                if arr.shape == (128,):
                    norm = float(np.linalg.norm(arr))
                    if norm > 1e-6:
                        legacy_dl[str(k)] = arr / norm

    num_workers = max(1, workers or min(4, cpu_count()))

    # If refresh_genders=True, fast-rescore visual gender probabilities on existing index
    need_gender_refresh = [
        fname for fname, rec in existing_records.items() if rec[2] is None
    ]
    if need_gender_refresh:
        print(
            f"Scoring {len(need_gender_refresh)} faces with InsightFace ONNX + Flip-TTA ({num_workers} workers)..."
        )
        with Pool(
            processes=num_workers,
            initializer=_init_worker,
            initargs=(db_folder, min_face_px),
        ) as pool:
            for fname, p_vis in tqdm(
                pool.imap_unordered(_refresh_gender_only, need_gender_refresh, chunksize=32),
                total=len(need_gender_refresh),
                desc="Scoring Genders",
            ):
                dl, sf, _, qual = existing_records[fname]
                existing_records[fname] = (dl, sf, p_vis, qual)

    # Process any new images not yet in existing_records (unless refresh_genders-only and index existed)
    to_process = []
    if not existing_records:
        to_process = sorted(all_files)
    elif not refresh_genders:
        to_process = sorted(all_files - set(existing_records))

    if to_process:
        tasks = [(fname, legacy_dl.get(fname)) for fname in to_process]
        has_remote = any(fname.startswith(("http://", "https://")) for fname, _ in tasks)
        task_stream = _iter_prefetched_tasks(tasks, bundled=bundled) if has_remote else tasks
        print(f"Extracting Dual-Engine features for {len(tasks)} images ({num_workers} workers)...")
        with Pool(
            processes=num_workers,
            initializer=_init_worker,
            initargs=(db_folder, min_face_px),
        ) as pool:
            for result in tqdm(
                pool.imap_unordered(_process_image, task_stream, chunksize=4 if has_remote else 32),
                total=len(tasks),
                desc="Dual-Engine Indexing",
            ):
                if result is None:
                    continue
                fname, dl, sf, p_vis, quality = result
                existing_records[fname] = (dl, sf, p_vis, quality)

    if not existing_records:
        print("No valid faces found to index.")
        return

    ordered_files = sorted(existing_records.keys())
    merged_meta = {
        f: manifest_meta.get(f) or existing_meta.get(f) or ("", "")
        for f in ordered_files
    }
    dl_mat = np.vstack([existing_records[f][0] for f in ordered_files]).astype(np.float32)
    sf_mat = np.vstack([existing_records[f][1] for f in ordered_files]).astype(np.float32)
    vis_probs = np.asarray(
        [existing_records[f][2] if existing_records[f][2] is not None else 0.5 for f in ordered_files],
        dtype=np.float32,
    )
    qualities = np.asarray([existing_records[f][3] for f in ordered_files], dtype=np.float32)

    mu_dlib = dl_mat.mean(axis=0).astype(np.float32)
    mu_sface = sf_mat.mean(axis=0).astype(np.float32)
    fused = fuse_embeddings(
        dl_mat,
        sf_mat,
        mu_dlib=mu_dlib,
        mu_sface=mu_sface,
        w_dlib=DEFAULT_W_DLIB,
        w_sface=DEFAULT_W_SFACE,
    )

    if dedup_threshold < 1.0:
        keep_idx = deduplicate_vectors(
            ordered_files,
            fused,
            quality_scores=qualities,
            similarity_threshold=dedup_threshold,
            person_keys=[person_key(merged_meta[f][0]) for f in ordered_files],
        )
        if len(keep_idx) != len(ordered_files):
            print(
                f"Deduplication (@ {dedup_threshold:.2f} cos_sim): "
                f"kept {len(keep_idx)} unique faces, collapsed {len(ordered_files) - len(keep_idx)} near-duplicates."
            )
            ordered_files = [ordered_files[i] for i in keep_idx]
            dl_mat = dl_mat[keep_idx]
            sf_mat = sf_mat[keep_idx]
            vis_probs = vis_probs[keep_idx]
            qualities = qualities[keep_idx]
            mu_dlib = dl_mat.mean(axis=0).astype(np.float32)
            mu_sface = sf_mat.mean(axis=0).astype(np.float32)
            fused = fuse_embeddings(
                dl_mat,
                sf_mat,
                mu_dlib=mu_dlib,
                mu_sface=mu_sface,
                w_dlib=DEFAULT_W_DLIB,
                w_sface=DEFAULT_W_SFACE,
            )

    gender_weights, gender_bias = fit_embedding_gender_probe(fused, vis_probs)
    if gender_weights is not None:
        logits = np.clip(fused @ gender_weights + gender_bias, -20.0, 20.0)
        emb_probs = 1.0 / (1.0 + np.exp(-logits))
    else:
        emb_probs = [None] * len(ordered_files)

    genders = []
    for f, pv, pe in zip(ordered_files, vis_probs, emb_probs):
        g = _consensus_gender_label(float(pv), None if pe is None else float(pe))
        if g == "Unknown":
            mg = manifest_genders.get(f)
            if mg == "Male" and float(pv) >= 0.30:
                g = "Male"
            elif mg == "Female" and float(pv) <= 0.70:
                g = "Female"
            elif mg is None and pe is not None:
                # Rescues high-confidence non-contradictory labels left ambiguous by Caffe/borderline cuts
                if float(pv) >= 0.70 and float(pe) >= 0.55:
                    g = "Male"
                elif float(pv) <= 0.30 and float(pe) <= 0.45:
                    g = "Female"
        genders.append(g)

    male_c = sum(1 for g in genders if g == "Male")
    female_c = sum(1 for g in genders if g == "Female")
    unk_c = sum(1 for g in genders if g == "Unknown")
    print(f"Consensus gender breakdown -> Male: {male_c}, Female: {female_c}, Excluded/Ambiguous: {unk_c}")

    ordered_names = [merged_meta[f][0] for f in ordered_files]
    ordered_sources = [merged_meta[f][1] for f in ordered_files]

    print(f"Saving {len(ordered_files)} indexed faces to '{index_file}'...")
    _atomic_save_npz(
        index_file,
        filenames=np.asarray(ordered_files),
        display_names=np.asarray(ordered_names),
        sources=np.asarray(ordered_sources),
        dlib_encodings=dl_mat.astype(np.float16),
        sface_encodings=sf_mat.astype(np.float16),
        genders=np.asarray(genders),
        vis_male_probs=vis_probs,
        quality_scores=qualities,
        mu_dlib=mu_dlib,
        mu_sface=mu_sface,
        w_dlib=np.float32(DEFAULT_W_DLIB),
        w_sface=np.float32(DEFAULT_W_SFACE),
        gender_weights=gender_weights if gender_weights is not None else np.empty((0,), dtype=np.float32),
        gender_bias=np.float32(gender_bias),
    )

    if save_verified_manifest:
        verified_records = []
        for f, n, s in zip(ordered_files, ordered_names, ordered_sources):
            if f.startswith(("http://", "https://")):
                rec = {"url": f, "name": n, "source": s}
                if f in manifest_genders:
                    rec["gender"] = manifest_genders[f]
                verified_records.append(rec)
        with open(save_verified_manifest, "w", encoding="utf-8") as fh:
            json.dump(verified_records, fh, indent=2)
        print(f"Saved {len(verified_records)} deduplicated remote records to '{save_verified_manifest}'.")

    if not remote_only and legacy_encodings_file:
        _atomic_save_npy(
            legacy_encodings_file,
            {f: dl_mat[i] for i, f in enumerate(ordered_files)},
        )
    if not remote_only and legacy_genders_file:
        _atomic_save_npy(
            legacy_genders_file,
            {f: genders[i] for i, f in enumerate(ordered_files)},
        )

    if (build_ann or len(ordered_files) > ANN_THRESHOLD_COUNT) and hnswlib is not None:
        print(f"Building HNSW ANN index -> '{hnsw_file}'...")
        ann = hnswlib.Index(space="cosine", dim=fused.shape[1])
        ann.init_index(max_elements=len(ordered_files), ef_construction=200, M=32)
        ann.add_items(fused, np.arange(len(ordered_files)))
        tmp_hnsw = f"{hnsw_file}.tmp.{os.getpid()}"
        ann.save_index(tmp_hnsw)
        os.replace(tmp_hnsw, hnsw_file)

    print(f"Completed in {time.time() - start_time:.2f}s.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build PhotoCOPY Dual-Engine face index.")
    parser.add_argument("--db-folder", default=DB_FOLDER, help="Face dataset folder.")
    parser.add_argument("--add-folder", default=None, help="Optional folder of new images to import first.")
    parser.add_argument("--index", default=INDEX_FILE, help="Output .npz Dual-Engine index.")
    parser.add_argument("--hnsw", default=HNSW_FILE, help="Output HNSW ANN index path.")
    parser.add_argument("--workers", type=int, default=None, help="Worker process count.")
    parser.add_argument("--min-face-px", type=int, default=36, help="Minimum face bounding-box side in pixels.")
    parser.add_argument("--dedup-threshold", type=float, default=0.90)
    parser.add_argument("--build-ann", action="store_true")
    parser.add_argument("--include-bundled", action="store_true", help="Add the licensed portrait collection shipped with the app.")
    parser.add_argument(
        "--refresh-genders",
        action="store_true",
        help="Re-score genders with InsightFace ONNX + Embedding Consensus on existing index.",
    )
    parser.add_argument(
        "--remote-manifest",
        default=None,
        help="Optional JSON file of external image URLs/records to index without storing files locally.",
    )
    parser.add_argument(
        "--remote-only",
        action="store_true",
        help="Ignore local static/generic_face_database and index exclusively from --remote-manifest.",
    )
    parser.add_argument(
        "--save-verified-manifest",
        default=None,
        help="Write surviving deduplicated remote records back to this JSON manifest.",
    )
    parser.add_argument(
        "--optimize-storage",
        action="store_true",
        help="Downscale oversized (>220KB) local DB images to 560px JPEGs before indexing.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    freeze_support()
    args = parse_args()
    if args.add_folder:
        ingest_folder(args.add_folder, args.db_folder)
    if args.optimize_storage:
        optimize_local_storage(args.db_folder)
    build_index(
        db_folder=args.db_folder,
        index_file=args.index,
        hnsw_file=args.hnsw,
        workers=args.workers,
        min_face_px=args.min_face_px,
        dedup_threshold=args.dedup_threshold,
        build_ann=args.build_ann,
        refresh_genders=args.refresh_genders,
        remote_manifest=args.remote_manifest,
        remote_only=args.remote_only,
        save_verified_manifest=args.save_verified_manifest,
        include_bundled=args.include_bundled,
    )
