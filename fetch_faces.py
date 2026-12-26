"""Public dataset & open-license portrait fetcher (Hugging Face ImageFolder repos, Wikimedia Commons, URL lists).

Discovers permanent, non-expiring public portrait URLs across curated global repositories,
validates clear single-person human faces via YuNet, and writes zero-disk-bloat manifests
(`remote_faces.json`) or optional compact 560px local JPEGs for `create_db.py`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from PIL import Image, ImageOps

from face_utils import DB_FOLDER, FacePipeline

USER_AGENT = "PhotoCOPY-DatasetBuilder/2.0 (https://github.com/murugnn/photo-copy-deployment)"
WIKIMEDIA_API = "https://commons.wikimedia.org/w/api.php"
WIKIDATA_SPARQL_API = "https://query.wikidata.org/sparql"
HF_ROWS_API = "https://datasets-server.huggingface.co/rows"
HF_API_BASE = "https://huggingface.co/api/datasets"

SUPPORTED_IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp")
WIKI_SKIP_KEYWORDS = (
    "logo",
    "signature",
    "autograph",
    "plaque",
    "poster",
    "stamp",
    "grave",
    "tombstone",
    "statue",
    "caricature",
    "flag_of",
    "coat_of_arms",
    "map_of",
    "icon",
    "cast_of",
    "group_",
    "audio",
    "collage",
)

# Permanent 100%-labelled celebrity Hugging Face ImageFolder datasets (raw `resolve/main/...` URLs)
CURATED_HF_CELEB_DATASETS: list[dict[str, Any]] = [
    {
        "dataset": "AI-Solutions-KK/face_recognition_dataset",
        "subpath": "face_recognition_dataset",
        "per_dir_limit": 24,
        "total_limit": 2400,
        "name_from_parent": True,
        "source": "Hugging Face · Celebrity Faces",
    },
    {
        "dataset": "KejuMozarella/CelebrityFacesDataset",
        "subpath": "",
        "per_dir_limit": 25,
        "total_limit": 450,
        "name_from_parent": True,
        "source": "Hugging Face · Hollywood Icons",
    },
    {
        "dataset": "Rayyyannnn/bollywood_celeb_faces",
        "subpath": "bollywood_celeb_faces/bollywood_celeb_faces",
        "per_dir_limit": 8,
        "total_limit": 850,
        "name_from_parent": True,
        "source": "Hugging Face · Bollywood Cinema",
    },
    {
        "dataset": "chitwang/celeb-images",
        "subpath": "celebrities",
        "per_dir_limit": 8,
        "total_limit": 950,
        "name_from_parent": True,
        "source": "Hugging Face · Indian Stars",
    },
]

# Consolidated high-yield Wikidata SPARQL queries (respects WDQS 1 req/min rate limit with P21 genders)
CURATED_WIKIDATA_COHORTS: list[dict[str, Any]] = [
    {
        "source": "Wikidata · Indian Stars",
        "limit": 2600,
        "sparql": """SELECT ?personLabel ?img ?gender WHERE {
  VALUES ?occ { wd:Q33999 wd:Q10800557 wd:Q177220 wd:Q12299841 }
  ?person wdt:P31 wd:Q5 ; wdt:P27 wd:Q668 ; wdt:P106 ?occ ; wdt:P18 ?img ; wikibase:sitelinks ?sl .
  OPTIONAL { ?person wdt:P21 ?gender . }
  FILTER(?sl >= 5) SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
} LIMIT 3000""",
    },
    {
        "source": "Wikidata · East Asian & Global Stars",
        "limit": 2200,
        "sparql": """SELECT ?personLabel ?img ?gender WHERE {
  VALUES ?c { wd:Q884 wd:Q17 wd:Q148 wd:Q8646 wd:Q865 wd:Q155 wd:Q96 wd:Q414 wd:Q79 wd:Q1033 wd:Q258 }
  VALUES ?occ { wd:Q33999 wd:Q10800557 wd:Q177220 wd:Q937857 }
  ?person wdt:P31 wd:Q5 ; wdt:P27 ?c ; wdt:P106 ?occ ; wdt:P18 ?img ; wikibase:sitelinks ?sl .
  OPTIONAL { ?person wdt:P21 ?gender . }
  FILTER(?sl >= 10) SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
} LIMIT 2600""",
    },
]

# Wikimedia Commons curated Indian & East Asian actor/actress subcategories (multi-pose named entries)
CURATED_WIKIMEDIA_CATEGORIES: list[dict[str, Any]] = [
    {"category": "Category:Hindi film actresses", "subcats": True, "per_subcat": 3, "limit": 500, "source": "Wikimedia · Hindi Cinema"},
    {"category": "Category:Hindi film actors", "subcats": True, "per_subcat": 3, "limit": 350, "source": "Wikimedia · Hindi Cinema"},
    {"category": "Category:Malayalam film actresses", "subcats": True, "per_subcat": 3, "limit": 350, "source": "Wikimedia · Malayalam Cinema"},
    {"category": "Category:Malayalam male film actors", "subcats": True, "per_subcat": 3, "limit": 350, "source": "Wikimedia · Malayalam Cinema"},
    {"category": "Category:Tamil film actresses", "subcats": True, "per_subcat": 3, "limit": 320, "source": "Wikimedia · Tamil Cinema"},
    {"category": "Category:Tamil male film actors", "subcats": True, "per_subcat": 3, "limit": 320, "source": "Wikimedia · Tamil Cinema"},
    {"category": "Category:Telugu film actresses", "subcats": True, "per_subcat": 3, "limit": 260, "source": "Wikimedia · Telugu Cinema"},
    {"category": "Category:Kannada film actresses", "subcats": True, "per_subcat": 3, "limit": 180, "source": "Wikimedia · Kannada Cinema"},
    {"category": "Category:Kannada male film actors", "subcats": True, "per_subcat": 3, "limit": 180, "source": "Wikimedia · Kannada Cinema"},
    {"category": "Category:Actors from South Korea", "subcats": True, "per_subcat": 3, "limit": 220, "source": "Wikimedia · East Asian Cinema"},
    {"category": "Category:Actresses from South Korea", "subcats": True, "per_subcat": 3, "limit": 220, "source": "Wikimedia · East Asian Cinema"},
    {"category": "Category:Actors from Japan", "subcats": True, "per_subcat": 3, "limit": 200, "source": "Wikimedia · East Asian Cinema"},
    {"category": "Category:Actresses from Japan", "subcats": True, "per_subcat": 3, "limit": 220, "source": "Wikimedia · East Asian Cinema"},
]


def _http_get_json_with_headers(url: str, timeout: float = 15.0) -> tuple[Any, dict[str, str]]:
    last_err: Exception | None = None
    for attempt in range(3):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                headers = {k.lower(): v for k, v in resp.headers.items()}
                return json.loads(resp.read().decode("utf-8")), headers
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (429, 502, 503, 504) and attempt < 2:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                delay = float(retry_after) if (retry_after and retry_after.isdigit()) else 2.5 * (attempt + 1)
                time.sleep(min(delay, 20.0))
                continue
            raise
        except Exception as exc:
            last_err = exc
            if attempt < 2:
                time.sleep(0.8)
                continue
            raise
    raise last_err  # pragma: no cover


def _http_get_json(url: str, timeout: float = 15.0) -> Any:
    payload, _ = _http_get_json_with_headers(url, timeout=timeout)
    return payload


def _http_get_bytes(url: str, timeout: float = 12.0, max_bytes: int = 8 * 1024 * 1024) -> bytes:
    last_err: Exception | None = None
    for attempt in range(3):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read(max_bytes)
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (429, 502, 503, 504) and attempt < 2:
                time.sleep(1.0 * (attempt + 1))
                continue
            raise
        except Exception as exc:
            last_err = exc
            if attempt < 2:
                time.sleep(0.5)
                continue
            raise
    raise last_err  # pragma: no cover


def _clean_celebrity_name(raw_name: str) -> str:
    """Normalizes folder/category titles like `pins_Adriana Lima` or `Category:Kiara Advani`."""
    name = str(raw_name or "").strip()
    if name.startswith("Category:"):
        name = name[len("Category:") :]
    if name.startswith("pins_"):
        name = name[len("pins_") :]
    name = re.sub(r"[_]+", " ", name)
    name = re.sub(r"\s*\([^)]*\)\s*$", "", name).strip()
    # Skip non-person numeric IDs, Wikidata unresolved Q-IDs, or generic folder names
    if not name or name.isdigit() or name.lower() in {"data", "archive", "train", "test", "valid"}:
        return ""
    if re.fullmatch(r"data_\d+", name.lower()) or re.fullmatch(r"q\d+", name.lower()):
        return ""
    return " ".join(part.capitalize() if part.islower() else part for part in name.split())


def _parse_next_link(link_header: str | None) -> str | None:
    if not link_header:
        return None
    match = re.search(r'<([^>]+)>;\s*rel="next"', link_header)
    return match.group(1) if match else None


def _hf_resolve_url(dataset: str, repo_path: str) -> str:
    encoded = urllib.parse.quote(repo_path.lstrip("/"), safe="/")
    return f"https://huggingface.co/datasets/{dataset}/resolve/main/{encoded}"


def _fetch_hf_tree_entries(url: str) -> tuple[list[dict[str, Any]], str | None]:
    payload, headers = _http_get_json_with_headers(url, timeout=18.0)
    entries = payload if isinstance(payload, list) else []
    next_url = _parse_next_link(headers.get("link"))
    return entries, next_url


def list_huggingface_tree_records(
    dataset: str,
    subpath: str = "",
    per_dir_limit: int = 25,
    total_limit: int = 1000,
    dir_limit: int = 1200,
    name_from_parent: bool = False,
    source_label: str | None = None,
) -> list[dict[str, str]]:
    """
    Lists permanent raw `resolve/main/...` image URLs from a public Hugging Face
    ImageFolder dataset without expiring pre-signed URLs.
    """
    source = source_label or f"Hugging Face · {dataset.split('/')[-1]}"
    sub = subpath.strip("/")
    base = f"{HF_API_BASE}/{dataset}/tree/main"
    root_url = f"{base}/{urllib.parse.quote(sub, safe='/')}?recursive=false&limit=1000" if sub else f"{base}?recursive=false&limit=1000"

    dirs: list[str] = []
    root_files: list[str] = []
    next_url: str | None = root_url
    while next_url and (len(dirs) < dir_limit and len(root_files) < total_limit):
        entries, next_url = _fetch_hf_tree_entries(next_url)
        for item in entries:
            itype = item.get("type")
            ipath = str(item.get("path", ""))
            if itype == "directory":
                dirs.append(ipath)
            elif itype == "file" and ipath.lower().endswith(SUPPORTED_IMAGE_SUFFIXES):
                root_files.append(ipath)

    records: list[dict[str, str]] = []
    seen_urls: set[str] = set()

    for fpath in root_files[:total_limit]:
        url = _hf_resolve_url(dataset, fpath)
        if url not in seen_urls:
            seen_urls.add(url)
            records.append({"url": url, "name": "", "source": source})

    if dirs and len(records) < total_limit:
        selected_dirs = dirs[:dir_limit]

        def _list_subdir(dir_path: str) -> list[dict[str, str]]:
            time.sleep(0.05)
            sub_url = f"{base}/{urllib.parse.quote(dir_path, safe='/')}?recursive=false&limit={min(1000, max(50, per_dir_limit * 2))}"
            items = _http_get_json(sub_url, timeout=15.0)
            if not isinstance(items, list):
                return []
            parent_label = _clean_celebrity_name(dir_path.rsplit("/", 1)[-1]) if name_from_parent else ""
            out: list[dict[str, str]] = []
            for item in items:
                if item.get("type") != "file":
                    continue
                ipath = str(item.get("path", ""))
                if not ipath.lower().endswith(SUPPORTED_IMAGE_SUFFIXES):
                    continue
                url = _hf_resolve_url(dataset, ipath)
                out.append({"url": url, "name": parent_label, "source": source})
                if len(out) >= per_dir_limit:
                    break
            return out

        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(_list_subdir, d) for d in selected_dirs]
            for fut in as_completed(futs):
                try:
                    chunk = fut.result()
                except Exception:
                    continue
                for rec in chunk:
                    if rec["url"] in seen_urls:
                        continue
                    seen_urls.add(rec["url"])
                    records.append(rec)
                    if len(records) >= total_limit:
                        break
                if len(records) >= total_limit:
                    break

    return records[:total_limit]


def _query_wikimedia_files_in_category(cat_title: str, limit: int) -> list[tuple[str, str]]:
    """Returns `(image_url, page_title)` pairs directly attached to a Wikimedia category."""
    urls: list[tuple[str, str]] = []
    gcmcontinue: str | None = None

    while len(urls) < limit:
        params = {
            "action": "query",
            "generator": "categorymembers",
            "gcmtitle": cat_title,
            "gcmtype": "file",
            "gcmlimit": str(min(50, limit - len(urls))),
            "prop": "imageinfo",
            "iiprop": "url|mime|size",
            "iiurlwidth": "640",
            "format": "json",
        }
        if gcmcontinue:
            params["gcmcontinue"] = gcmcontinue

        data = _http_get_json(f"{WIKIMEDIA_API}?{urllib.parse.urlencode(params)}")
        pages = (data.get("query") or {}).get("pages") or {}
        for page in pages.values():
            infos = page.get("imageinfo") or []
            if not infos:
                continue
            info = infos[0]
            mime = str(info.get("mime", ""))
            if not mime.startswith("image/") or mime == "image/svg+xml":
                continue
            title = str(page.get("title", ""))
            title_lower = title.lower()
            if any(bad in title_lower for bad in WIKI_SKIP_KEYWORDS):
                continue
            thumb_url = info.get("thumburl") or info.get("url")
            if thumb_url:
                urls.append((str(thumb_url), title))
                if len(urls) >= limit:
                    break

        gcmcontinue = (data.get("continue") or {}).get("gcmcontinue")
        if not gcmcontinue:
            break

    return urls


def list_wikimedia_category_urls(category: str, limit: int = 200) -> list[str]:
    """Queries Wikimedia Commons MediaWiki API for portrait URLs inside a category."""
    cat_title = category if category.startswith("Category:") else f"Category:{category}"
    return [u for u, _title in _query_wikimedia_files_in_category(cat_title, limit=limit)]


def list_wikimedia_records(
    category: str,
    limit: int = 200,
    include_subcats: bool = False,
    per_subcat: int = 2,
    source_label: str = "Wikimedia Commons",
    require_name: bool = False,
) -> list[dict[str, str]]:
    """Lists Wikimedia Commons portrait records with clean celebrity names from subcategories."""
    cat_title = category if category.startswith("Category:") else f"Category:{category}"
    records: list[dict[str, str]] = []
    seen_urls: set[str] = set()

    if not require_name:
        for url, _title in _query_wikimedia_files_in_category(cat_title, limit=limit):
            if url not in seen_urls:
                seen_urls.add(url)
                records.append({"url": url, "name": "", "source": source_label})

    if include_subcats and len(records) < limit:
        sub_params = {
            "action": "query",
            "list": "categorymembers",
            "cmtitle": cat_title,
            "cmtype": "subcat",
            "cmlimit": "250",
            "format": "json",
        }
        try:
            sub_data = _http_get_json(f"{WIKIMEDIA_API}?{urllib.parse.urlencode(sub_params)}")
            subcats = [
                str(x["title"])
                for x in (sub_data.get("query") or {}).get("categorymembers", [])
                if str(x.get("title", "")).startswith("Category:")
            ]
        except Exception:
            subcats = []

        targets = []
        for sc in subcats:
            lower_sc = sc.lower()
            if any(skip in lower_sc for skip in ("by ", "in ", "actors from", "actresses from", "black and white")):
                continue
            celeb_name = _clean_celebrity_name(sc)
            if celeb_name:
                targets.append((sc, celeb_name))

        def _fetch_sc(item: tuple[str, str]) -> list[tuple[str, str]]:
            sc_title, cname = item
            try:
                files = _query_wikimedia_files_in_category(sc_title, limit=per_subcat)
            except Exception:
                return []
            return [(u, cname) for u, _title in files]

        with ThreadPoolExecutor(max_workers=4) as pool:
            for chunk in pool.map(_fetch_sc, targets):
                for url, cname in chunk:
                    if url not in seen_urls:
                        seen_urls.add(url)
                        records.append({"url": url, "name": cname, "source": source_label})
                        if len(records) >= limit:
                            break
                if len(records) >= limit:
                    break

    return records[:limit]


def list_huggingface_image_urls(
    dataset: str,
    config: str = "default",
    split: str = "train",
    limit: int = 300,
    image_column: str = "image",
) -> list[str]:
    """Streams image URLs from public Hugging Face datasets via datasets-server REST API."""
    urls: list[str] = []
    offset = 0
    page_size = 100

    while len(urls) < limit:
        batch = min(page_size, limit - len(urls))
        params = urllib.parse.urlencode(
            {
                "dataset": dataset,
                "config": config,
                "split": split,
                "offset": str(offset),
                "length": str(batch),
            }
        )
        data = _http_get_json(f"{HF_ROWS_API}?{params}")
        rows = data.get("rows") or []
        if not rows:
            break
        for item in rows:
            row = item.get("row") or {}
            img_val = row.get(image_column)
            if isinstance(img_val, dict) and img_val.get("src"):
                urls.append(str(img_val["src"]))
            elif isinstance(img_val, str) and img_val.startswith(("http://", "https://")):
                urls.append(img_val)
        offset += len(rows)
        if len(rows) < batch:
            break

    return urls[:limit]


def _is_dominant_single_face(pipeline: FacePipeline, rgb_check, min_box_size: int = 44) -> tuple[bool, Any]:
    """Rejects blurry tiny crops and crowded group photos with competing similarly sized faces."""
    h, w = rgb_check.shape[:2]
    if min(h, w) < 160:
        return False, None

    det = pipeline.detect_primary_face(
        rgb_check, min_box_size=min_box_size, allow_hog_fallback=False, require_human=True
    )
    if det is None:
        return False, None

    # Check if there is a competing secondary face of nearly equal prominence (crowd shot)
    yunet = pipeline._get_yunet()
    if yunet is not None:
        import cv2

        bgr = cv2.cvtColor(rgb_check, cv2.COLOR_RGB2BGR)
        yunet.setInputSize((w, h))
        _, faces = yunet.detect(bgr)
        if faces is not None and len(faces) > 1:
            areas = sorted(
                (float(r[2] * r[3]) for r in faces if r[2] >= 28 and r[3] >= 28 and r[14] >= 0.55),
                reverse=True,
            )
            if len(areas) >= 2 and areas[1] > areas[0] * 0.42:
                return False, None

    return True, det


def _validate_and_store_url(
    url: str,
    pipeline: FacePipeline,
    output_folder: str,
    remote_only: bool = False,
    max_dim: int = 560,
) -> str | None:
    """Downloads URL, verifies a clear single primary face via YuNet, and saves cropped portrait or returns URL."""
    import numpy as np

    try:
        raw = _http_get_bytes(url)
        with Image.open(io.BytesIO(raw)) as img:
            img = ImageOps.exif_transpose(img)
            if img.mode == "P" and "transparency" in img.info:
                img = img.convert("RGBA")
            if img.mode != "RGB":
                img = img.convert("RGB")
            rgb_check = np.ascontiguousarray(img, dtype=np.uint8)
            ok, det = _is_dominant_single_face(pipeline, rgb_check, min_box_size=44)
            if not ok or det is None:
                return None

            if remote_only:
                return url

            iw, ih = img.size
            if iw > ih * 1.25:
                top, right, bottom, left = det[0]
                cx, cy = (left + right) / 2.0, (top + bottom) / 2.0
                fh = max(1, bottom - top)
                crop_h = min(ih, max(int(fh * 2.5), int(ih * 0.85)))
                crop_w = min(iw, int(crop_h * 0.8))
                x1 = max(0, min(iw - crop_w, int(cx - crop_w / 2)))
                y1 = max(0, min(ih - crop_h, int(cy - crop_h * 0.42)))
                img = img.crop((x1, y1, x1 + crop_w, y1 + crop_h))

            resampling = getattr(Image, "Resampling", Image).LANCZOS
            img.thumbnail((max_dim, max_dim), resampling)
            os.makedirs(output_folder, exist_ok=True)
            digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:14]
            fname = f"pub_{digest}.jpg"
            out_path = os.path.join(output_folder, fname)
            img.save(out_path, format="JPEG", quality=88, optimize=True)
            return out_path
    except Exception:
        return None


def _load_manifest_records(path: str) -> list[dict[str, str]]:
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        out: list[dict[str, str]] = []
        for item in data:
            if isinstance(item, str) and item.startswith(("http://", "https://")):
                out.append({"url": item, "name": "", "source": ""})
            elif isinstance(item, dict) and str(item.get("url", "")).startswith(("http://", "https://")):
                rec = {
                    "url": str(item["url"]),
                    "name": str(item.get("name", "")),
                    "source": str(item.get("source", "")),
                }
                if item.get("gender") in ("Male", "Female"):
                    rec["gender"] = str(item["gender"])
                out.append(rec)
        return out
    except Exception:
        return []


def fetch_and_filter(
    urls: list[str],
    output_folder: str = DB_FOLDER,
    remote_manifest: str | None = None,
    workers: int = 8,
) -> list[str]:
    """Downloads and face-filters candidate URLs concurrently (plain URL manifest format)."""
    pipeline = FacePipeline()
    remote_only = bool(remote_manifest)
    accepted: list[str] = []

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {
            pool.submit(
                _validate_and_store_url,
                url,
                pipeline,
                output_folder,
                remote_only,
            ): url
            for url in urls
        }
        for fut in as_completed(futures):
            res = fut.result()
            if res:
                accepted.append(res)

    if remote_manifest:
        existing = [r["url"] for r in _load_manifest_records(remote_manifest)]
        merged = sorted(set(existing) | set(accepted))
        with open(remote_manifest, "w", encoding="utf-8") as fh:
            json.dump(merged, fh, indent=2)
        print(f"Saved {len(merged)} verified remote face URLs to '{remote_manifest}'.")
    else:
        print(f"Saved {len(accepted)}/{len(urls)} verified portrait images into '{output_folder}'.")

    return accepted


def fetch_and_filter_records(
    records: list[dict[str, str]],
    remote_manifest: str,
    workers: int = 20,
    wikimedia_workers: int = 2,
    replace_manifest: bool = False,
) -> list[dict[str, str]]:
    """
    Validates structured public-repo portrait records (`url`, `name`, `source`)
    and writes clean deduplicated metadata records to `remote_manifest`.
    Uses higher concurrency for fast CDN hosts (Hugging Face) and gentle rate-safe
    concurrency for Wikimedia Commons.
    """
    pipeline = FacePipeline()
    fast_recs = [r for r in records if "wikimedia.org" not in r["url"]]
    wiki_recs = [r for r in records if "wikimedia.org" in r["url"]]

    by_url: dict[str, dict[str, str]] = {}
    if not replace_manifest:
        for r in _load_manifest_records(remote_manifest):
            by_url[r["url"]] = r

    def _run_batch(batch: list[dict[str, str]], max_w: int, throttle: float = 0.0) -> list[dict[str, str]]:
        ok_list: list[dict[str, str]] = []
        if not batch:
            return ok_list

        def _check(rec: dict[str, str]) -> dict[str, str] | None:
            if throttle > 0:
                time.sleep(throttle)
            res = _validate_and_store_url(rec["url"], pipeline, DB_FOLDER, remote_only=True)
            return rec if res else None

        with ThreadPoolExecutor(max_workers=max(1, max_w)) as pool:
            futs = [pool.submit(_check, rec) for rec in batch if rec["url"] not in by_url]
            for i, fut in enumerate(as_completed(futs), 1):
                rec = fut.result()
                if rec is not None:
                    ok_list.append(rec)
                if i % 500 == 0 or i == len(futs):
                    print(f"  Validated {i}/{len(futs)} candidates (accepted={len(ok_list)})...")
        return ok_list

    print(f"Validating {len(fast_recs)} CDN portrait URLs ({workers} workers)...")
    for rec in _run_batch(fast_recs, workers):
        by_url[rec["url"]] = rec

    if wiki_recs:
        print(f"Validating {len(wiki_recs)} Wikimedia portrait URLs ({wikimedia_workers} gentle workers)...")
        for rec in _run_batch(wiki_recs, wikimedia_workers, throttle=0.06):
            by_url[rec["url"]] = rec

    merged = sorted(by_url.values(), key=lambda r: (r["source"], r["name"], r["url"]))
    with open(remote_manifest, "w", encoding="utf-8") as fh:
        json.dump(merged, fh, indent=2)
    print(f"Saved {len(merged)} verified portrait records to '{remote_manifest}'.")
    return merged


def list_wikidata_celebrity_records(
    sparql: str,
    source_label: str = "Wikidata · Famous Figures",
    limit: int = 1200,
) -> list[dict[str, str]]:
    """
    Queries Wikidata SPARQL for famous named people with Commons `P18` portraits
    and batch-resolves filenames into 560px Wikimedia thumbnail URLs (50 titles/call).
    """
    url = f"{WIKIDATA_SPARQL_API}?{urllib.parse.urlencode({'query': sparql, 'format': 'json'})}"
    bindings: list[dict[str, Any]] = []
    for attempt in range(4):
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "application/sparql-results+json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=55.0) as resp:
                bindings = (json.loads(resp.read().decode("utf-8")).get("results") or {}).get("bindings") or []
                break
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 502, 503, 504) and attempt < 3:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                wait_s = float(retry_after) if (retry_after and retry_after.isdigit()) else (62.0 if exc.code == 429 else 5.0)
                print(f"  Wikidata rate-limit/HTTP {exc.code}; waiting {min(wait_s, 65.0):.0f}s before retry...")
                time.sleep(min(wait_s, 65.0))
                continue
            raise
        except (TimeoutError, urllib.error.URLError, OSError) as exc:
            if attempt < 3:
                print(f"  Wikidata transient error ({exc}); retrying in 5s...")
                time.sleep(5.0)
                continue
            raise

    # Keep at most 1 portrait per famous person per SPARQL query, carrying optional Wikidata P21 gender
    title_to_meta: dict[str, tuple[str, str]] = {}
    seen_people: set[str] = set()
    for row in bindings:
        raw_name = ((row.get("personLabel") or {}).get("value")) or ""
        celeb_name = _clean_celebrity_name(raw_name)
        img_val = ((row.get("img") or {}).get("value")) or ""
        if not celeb_name or not img_val:
            continue
        name_key = celeb_name.lower()
        if name_key in seen_people:
            continue
        raw_fname = urllib.parse.unquote(img_val.rsplit("/", 1)[-1]).replace("_", " ")
        lower_fname = raw_fname.lower()
        if any(bad in lower_fname for bad in WIKI_SKIP_KEYWORDS) or lower_fname.endswith((".svg", ".tif", ".tiff", ".ogv", ".webm")):
            continue
        gender_uri = ((row.get("gender") or {}).get("value")) or ""
        p21_gender = "Male" if gender_uri.endswith("Q6581097") else ("Female" if gender_uri.endswith("Q6581072") else "")
        file_title = f"File:{raw_fname}"
        if file_title not in title_to_meta:
            title_to_meta[file_title] = (celeb_name, p21_gender)
            seen_people.add(name_key)
        if len(title_to_meta) >= limit:
            break

    all_titles = list(title_to_meta.keys())
    records: list[dict[str, str]] = []
    seen_urls: set[str] = set()

    def _resolve_batch(batch_titles: list[str]) -> list[dict[str, str]]:
        params = {
            "action": "query",
            "titles": "|".join(batch_titles),
            "prop": "imageinfo",
            "iiprop": "url|mime|size",
            "iiurlwidth": "560",
            "format": "json",
        }
        try:
            data = _http_get_json(f"{WIKIMEDIA_API}?{urllib.parse.urlencode(params)}", timeout=20.0)
        except Exception:
            return []
        qobj = data.get("query") or {}
        norm_map = {n["to"]: n["from"] for n in (qobj.get("normalized") or []) if "from" in n and "to" in n}
        redir_map = {r["to"]: r["from"] for r in (qobj.get("redirects") or []) if "from" in r and "to" in r}
        out: list[dict[str, str]] = []
        for page in (qobj.get("pages") or {}).values():
            infos = page.get("imageinfo") or []
            if not infos:
                continue
            info = infos[0]
            mime = str(info.get("mime", ""))
            if not mime.startswith("image/") or mime == "image/svg+xml":
                continue
            thumb_url = str(info.get("thumburl") or info.get("url") or "")
            if not thumb_url:
                continue
            ptitle = str(page.get("title", ""))
            orig_title = norm_map.get(redir_map.get(ptitle, ptitle), redir_map.get(ptitle, ptitle))
            meta = title_to_meta.get(orig_title) or title_to_meta.get(ptitle)
            if meta and meta[0]:
                rec = {"url": thumb_url, "name": meta[0], "source": source_label}
                if meta[1]:
                    rec["gender"] = meta[1]
                out.append(rec)
        return out

    batches = [all_titles[i : i + 50] for i in range(0, len(all_titles), 50)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for res in pool.map(_resolve_batch, batches):
            for rec in res:
                if rec["url"] not in seen_urls:
                    seen_urls.add(rec["url"])
                    records.append(rec)
    return records[:limit]


def list_lfw_celebrity_records(
    limit: int = 3800,
    per_person_limit: int = 2,
    exclude_names: set[str] | None = None,
) -> list[dict[str, str]]:
    """
    Loads named famous figures from `marcelohaps/lfw/train/metadata.csv`, keeping
    at most `per_person_limit` photos per celebrity for maximum identity breadth.
    """
    csv_url = "https://huggingface.co/datasets/marcelohaps/lfw/resolve/main/train/metadata.csv"
    raw_csv = _http_get_bytes(csv_url, timeout=20.0, max_bytes=4 * 1024 * 1024).decode("utf-8", errors="ignore")
    records: list[dict[str, str]] = []
    counts: dict[str, int] = {}
    excluded = exclude_names or set()

    for row in csv.DictReader(raw_csv.splitlines()):
        rel_path = str(row.get("file_name") or "").strip()
        raw_label = str(row.get("label_name") or row.get("identity") or "").strip()
        celeb = _clean_celebrity_name(raw_label)
        if not rel_path or not celeb:
            continue
        key = celeb.lower()
        if key in excluded or counts.get(key, 0) >= per_person_limit:
            continue
        counts[key] = counts.get(key, 0) + 1
        repo_path = rel_path if rel_path.startswith("train/") else f"train/{rel_path.lstrip('/')}"
        url = _hf_resolve_url("marcelohaps/lfw", repo_path)
        records.append({"url": url, "name": celeb, "source": "Hugging Face · Famous Faces (LFW)"})
        if len(records) >= limit:
            break
    return records


def collect_curated_global_records(total_cap: int = 16000) -> list[dict[str, str]]:
    """Discovers a 100%-labelled global celebrity & public figure portrait pool from HF, Wikidata & Wikimedia."""
    collected: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    known_names: set[str] = set()

    def _add_records(recs: list[dict[str, str]], label: str) -> None:
        added = 0
        for r in recs:
            cname = str(r.get("name", "")).strip()
            if not cname or r["url"] in seen_urls:
                continue
            seen_urls.add(r["url"])
            collected.append(r)
            known_names.add(cname.lower())
            added += 1
            if len(collected) >= total_cap:
                break
        print(f"  Discovered {added} labelled celebrity URLs from '{label}'.")

    for spec in CURATED_HF_CELEB_DATASETS:
        if len(collected) >= total_cap:
            break
        ds_limit = min(int(spec["total_limit"]), total_cap - len(collected))
        print(f"Scanning Hugging Face celebrity repo '{spec['dataset']}' (target={ds_limit})...")
        try:
            recs = list_huggingface_tree_records(
                dataset=spec["dataset"],
                subpath=spec.get("subpath", ""),
                per_dir_limit=int(spec.get("per_dir_limit", 25)),
                total_limit=ds_limit,
                dir_limit=int(spec.get("dir_limit", 1200)),
                name_from_parent=True,
                source_label=str(spec.get("source", "")),
            )
            _add_records(recs, spec["dataset"])
        except Exception as exc:
            print(f"  Skipped '{spec['dataset']}' due to error: {exc}")

    for wspec in CURATED_WIKIMEDIA_CATEGORIES:
        if len(collected) >= total_cap:
            break
        w_limit = min(int(wspec["limit"]), total_cap - len(collected))
        print(f"Scanning Wikimedia '{wspec['category']}' (target={w_limit})...")
        try:
            recs = list_wikimedia_records(
                category=str(wspec["category"]),
                limit=w_limit,
                include_subcats=bool(wspec.get("subcats", False)),
                per_subcat=int(wspec.get("per_subcat", 2)),
                source_label=str(wspec.get("source", "Wikimedia Commons")),
                require_name=True,
            )
            _add_records(recs, wspec["category"])
        except Exception as exc:
            print(f"  Skipped '{wspec['category']}' due to error: {exc}")

    for qspec in CURATED_WIKIDATA_COHORTS:
        if len(collected) >= total_cap:
            break
        q_limit = min(int(qspec["limit"]), total_cap - len(collected))
        print(f"Querying {qspec['source']} (target={q_limit})...")
        try:
            recs = list_wikidata_celebrity_records(
                sparql=str(qspec["sparql"]),
                source_label=str(qspec["source"]),
                limit=q_limit,
            )
            _add_records(recs, str(qspec["source"]))
        except Exception as exc:
            print(f"  Skipped '{qspec['source']}' due to error: {exc}")

    if len(collected) < total_cap:
        lfw_limit = min(2400, total_cap - len(collected))
        print(f"Scanning Hugging Face 'marcelohaps/lfw' named figures (target={lfw_limit})...")
        try:
            recs = list_lfw_celebrity_records(
                limit=lfw_limit,
                per_person_limit=2,
                exclude_names=known_names,
            )
            _add_records(recs, "marcelohaps/lfw")
        except Exception as exc:
            print(f"  Skipped 'marcelohaps/lfw' due to error: {exc}")

    return collected[:total_cap]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch face-verified celebrity portraits from public repos.")
    parser.add_argument(
        "--source",
        choices=("celebrities", "curated-global", "hf-tree", "wikimedia", "huggingface", "urls"),
        required=True,
        help="Public image source.",
    )
    parser.add_argument("--category", default="Category:Hindi film actresses", help="Wikimedia category.")
    parser.add_argument("--subcats", action="store_true", help="Traverse one level of Wikimedia subcategories.")
    parser.add_argument("--dataset", default="AI-Solutions-KK/face_recognition_dataset", help="Hugging Face dataset ID.")
    parser.add_argument("--subpath", default="", help="Optional subfolder inside HF ImageFolder repo.")
    parser.add_argument("--per-dir-limit", type=int, default=25, help="Max images per celebrity subfolder.")
    parser.add_argument("--name-from-parent", action="store_true", help="Derive person name from parent folder.")
    parser.add_argument("--config", default="default", help="Hugging Face dataset config (for datasets-server).")
    parser.add_argument("--split", default="train", help="Hugging Face dataset split (for datasets-server).")
    parser.add_argument("--image-column", default="image", help="Image column name in HF dataset.")
    parser.add_argument("--file", default=None, help="Text file of image URLs (one per line).")
    parser.add_argument("--limit", type=int, default=12000, help="Max candidate URLs to discover.")
    parser.add_argument("--output-folder", default=DB_FOLDER, help="Local DB folder.")
    parser.add_argument(
        "--remote-manifest",
        default=None,
        help="If set, store verified URLs/metadata in JSON instead of downloading images locally.",
    )
    parser.add_argument("--replace", action="store_true", help="Replace remote manifest instead of appending.")
    parser.add_argument(
        "--discover-only",
        action="store_true",
        help="Write discovered public-repo records to --remote-manifest without downloading images yet.",
    )
    parser.add_argument("--workers", type=int, default=20, help="Concurrent HTTP fetch workers.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.source in ("celebrities", "curated-global"):
        manifest = args.remote_manifest or "remote_faces.json"
        records = collect_curated_global_records(total_cap=args.limit)
        if args.discover_only:
            with open(manifest, "w", encoding="utf-8") as fh:
                json.dump(records, fh, indent=2)
            print(f"Discovered {len(records)} public-repo portrait records -> '{manifest}'.")
            return
        print(f"Discovered {len(records)} total public-repo portrait URLs; validating faces...")
        fetch_and_filter_records(
            records,
            remote_manifest=manifest,
            workers=args.workers,
            replace_manifest=args.replace,
        )
        return

    if args.source == "hf-tree":
        records = list_huggingface_tree_records(
            dataset=args.dataset,
            subpath=args.subpath,
            per_dir_limit=args.per_dir_limit,
            total_limit=args.limit,
            name_from_parent=args.name_from_parent,
        )
        if args.remote_manifest:
            fetch_and_filter_records(
                records,
                remote_manifest=args.remote_manifest,
                workers=args.workers,
                replace_manifest=args.replace,
            )
        else:
            fetch_and_filter([r["url"] for r in records], output_folder=args.output_folder, workers=args.workers)
        return

    if args.source == "wikimedia":
        records = list_wikimedia_records(
            args.category,
            limit=args.limit,
            include_subcats=args.subcats,
        )
        if args.remote_manifest:
            fetch_and_filter_records(
                records,
                remote_manifest=args.remote_manifest,
                workers=args.workers,
                replace_manifest=args.replace,
            )
        else:
            fetch_and_filter([r["url"] for r in records], output_folder=args.output_folder, workers=args.workers)
        return

    if args.source == "huggingface":
        urls = list_huggingface_image_urls(
            dataset=args.dataset,
            config=args.config,
            split=args.split,
            limit=args.limit,
            image_column=args.image_column,
        )
    else:
        if not args.file or not os.path.isfile(args.file):
            raise SystemExit("Provide --file pointing to a newline-delimited list of image URLs.")
        with open(args.file, "r", encoding="utf-8") as fh:
            urls = [line.strip() for line in fh if line.strip().startswith(("http://", "https://"))][: args.limit]

    print(f"Discovered {len(urls)} candidate URLs from {args.source}; validating faces...")
    fetch_and_filter(
        urls,
        output_folder=args.output_folder,
        remote_manifest=args.remote_manifest,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
