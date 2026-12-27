"""Automated unit and integration tests for PhotoCOPY Dual-Engine studio."""

from __future__ import annotations

import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

import app as app_module
from face_utils import (
    FaceIndex,
    FacePipeline,
    GenderClassifier,
    _load_score_calibration,
    cosine_to_percent,
    deduplicate_vectors,
    detect_gender,
    fuse_embeddings,
    load_image_rgb,
)


def _make_jpeg_bytes(width: int = 120, height: int = 80, exif_orientation: int | None = None) -> bytes:
    img = Image.new("RGB", (width, height), color=(120, 160, 200))
    buf = io.BytesIO()
    if exif_orientation is not None:
        exif = img.getexif()
        exif[0x0112] = exif_orientation
        img.save(buf, format="JPEG", exif=exif.tobytes())
    else:
        img.save(buf, format="JPEG")
    return buf.getvalue()


def _unit_vec(seed: int, dim: int = 128) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def _appearance_net(group: str) -> MagicMock:
    net = MagicMock()
    net.forward.return_value = np.array([[0.9, 0.1] if group == "Male" else [0.1, 0.9]])
    return net


def test_load_image_rgb_applies_exif_and_resizes():
    raw = _make_jpeg_bytes(width=120, height=80, exif_orientation=6)
    arr = load_image_rgb(io.BytesIO(raw), max_dimension=60)
    assert arr.shape[:2] == (60, 40)
    assert arr.dtype == np.uint8


def test_load_image_rgb_handles_rgba_png():
    img = Image.new("RGBA", (64, 64), color=(10, 20, 30, 128))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    arr = load_image_rgb(buf)
    assert arr.shape == (64, 64, 3)


def test_cosine_to_percent_normalizes_the_full_cosine_range():
    assert cosine_to_percent(-1.000001) == 0
    assert cosine_to_percent(-1.0) == 0
    assert cosine_to_percent(-0.5) == 25
    assert cosine_to_percent(0.0) == 50
    assert cosine_to_percent(0.20) == 60
    assert cosine_to_percent(0.4216) == 71.1
    assert cosine_to_percent(0.98) == 99
    assert cosine_to_percent(0.9997) == 99.9
    assert cosine_to_percent(1.0) == 100
    assert cosine_to_percent(1.000001) == 100


def test_gallery_score_references_are_monotonic_and_bound_to_the_archive(tmp_path):
    index_path = tmp_path / "test_index.npz"
    index_path.write_bytes(b"index")
    manifest_path = tmp_path / "remote_faces.json"
    manifest_path.write_text("[]")
    profile_file = tmp_path / "score_calibration.json"
    knots = [[-1.0, 0], [0.31, 60], [0.37, 74], [0.45, 86], [1.0, 100]]
    payload = {
        "version": 1,
        "standard_sface_weight": 0.60,
        "index_sha256": hashlib.sha256(index_path.read_bytes()).hexdigest(),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "profiles": {"standard": {"knots": knots}},
    }
    profile_file.write_text(json.dumps(payload))
    curve = _load_score_calibration(index_path, manifest_path)["standard"]
    assert cosine_to_percent(0.37, curve) == 74
    assert cosine_to_percent(0.41, curve) == 80
    assert cosine_to_percent(0.30, curve) < 60
    assert cosine_to_percent(0.9997, curve) == 99.9
    ticks = [cosine_to_percent(v, curve) for v in np.linspace(-1.0, 1.0, 201)]
    assert ticks == sorted(ticks)
    manifest_path.write_text("[{}]")
    assert not _load_score_calibration(index_path, manifest_path)


def test_score_breakdown_uses_the_calibration_for_mode_and_feature_path():
    def knots(typical):
        return np.array([[-1.0, 0], [typical, 74], [1.0, 100]])

    query = _unit_vec(105, dim=256)
    index = FaceIndex(
        filenames=["portrait.jpg"],
        fused_encodings=np.array([query]),
        gender_weights=_unit_vec(107, dim=256),
        score_calibration={
            "standard": knots(0.37), "cross_gender": knots(0.34), "geometry_cross_gender": knots(0.52),
        },
    )
    normal = index.score_breakdown(query, "portrait.jpg", 0.37, False)
    cross = index.score_breakdown(query, "portrait.jpg", 0.34, True)
    query[128:] = 0
    partial = index.score_breakdown(query, "portrait.jpg", 0.52, True)
    assert all(
        result["score_scale"] == "gallery_reference" and result["display_percent"] == 74
        for result in (normal, cross, partial)
    )
    assert partial["formula"] == "Cosine of facial geometry"


def test_detect_gender_clamps_bounds_and_handles_missing_net():
    rgb = np.zeros((100, 100, 3), dtype=np.uint8)
    assert detect_gender(None, rgb, (10, 90, 90, 10)) == "Unknown"

    fake_net = MagicMock()
    fake_net.forward.return_value = np.array([[0.1, 0.9]])
    assert detect_gender(fake_net, rgb, (50, 50, 50, 50)) == "Unknown"
    assert detect_gender(fake_net, rgb, (-10, 120, -5, -20)) == "Unknown"
    fake_net.forward.assert_not_called()

    assert detect_gender(fake_net, rgb, (-5, 110, 60, -5)) == "Female"
    fake_net.forward.assert_called_once()


def test_deduplicate_vectors_keeps_highest_quality_representative():
    base = _unit_vec(1, dim=256)
    near_dup = base + 0.01 * _unit_vec(2, dim=256)
    near_dup /= np.linalg.norm(near_dup)
    distinct = _unit_vec(3, dim=256)

    mat = np.vstack([base, near_dup, distinct])
    kept = deduplicate_vectors(
        ["low_qual.jpg", "sharp_dup.jpg", "other.jpg"],
        mat,
        quality_scores=[10.0, 95.0, 50.0],
        similarity_threshold=0.90,
    )
    assert kept == [1, 2]


def test_face_index_diversity_and_cached_cross_gender():
    q = _unit_vec(10, dim=256)
    # near_clone is almost identical to q; b is distinct Male; c, d are distinct Female
    clone = q + 0.02 * _unit_vec(11, dim=256)
    clone /= np.linalg.norm(clone)
    b = _unit_vec(12, dim=256)
    c = _unit_vec(13, dim=256)
    d = _unit_vec(14, dim=256)

    idx = FaceIndex(
        filenames=["a.jpg", "a_clone.jpg", "b.jpg", "c.jpg", "d.jpg"],
        fused_encodings=np.vstack([q, clone, b, c, d]),
        genders=["Male", "Male", "Male", "Female", "Female"],
    )

    top = idx.best_matches(q, top_k=3, diversity_threshold=0.85)
    top_names = [f for _, f in top]
    assert "a.jpg" in top_names
    assert "a_clone.jpg" not in top_names
    assert len(top_names) == 3

    cross = idx.cross_gender_matches(
        query_vec=q,
        user_gender="Male",
        db_folder="unused",
        gender_net=None,
        top_k=2,
    )
    assert {f for _, f in cross} == {"c.jpg", "d.jpg"}

    assert (
        idx.cross_gender_matches(
            query_vec=q,
            user_gender="Unknown",
            db_folder="unused",
            gender_net=None,
        )
        == []
    )


def test_distinct_results_extend_past_repeated_portraits():
    query = _unit_vec(20, dim=256)
    first = [f"repeat-{i}.jpg" for i in range(75)]
    second = query * 0.9 + _unit_vec(21, dim=256) * 0.45
    second /= np.linalg.norm(second)
    third = _unit_vec(22, dim=256)
    index = FaceIndex(
        filenames=[*first, "second.jpg", "third.jpg"],
        fused_encodings=np.vstack([*[query] * len(first), second, third]),
        display_names=[*["Alex Example"] * len(first), "Bela Example", "Cara Example"],
        genders=["Female"] * (len(first) + 2),
    )

    expected = [first[0], "second.jpg", "third.jpg"]
    assert [name for _, name in index.best_matches(query, diversity_threshold=0.72)] == expected
    assert [
        name for _, name in index.cross_gender_matches(query, "Male", "unused", None, diversity_threshold=0.72)
    ] == expected


def test_face_index_load_npz_and_legacy_fallback(tmp_path):
    db_dir = tmp_path / "db"
    db_dir.mkdir()
    (db_dir / "keep.jpg").write_bytes(b"fake")
    (db_dir / "keep2.jpg").write_bytes(b"fake2")

    dl = np.vstack([_unit_vec(1), _unit_vec(2)])
    sf = np.vstack([_unit_vec(3), _unit_vec(4)])
    npz_path = tmp_path / "face_index.npz"
    np.savez(
        npz_path,
        filenames=np.asarray(["keep.jpg", "gone.jpg"]),
        dlib_encodings=dl,
        sface_encodings=sf,
        genders=np.asarray(["Female", "Male"]),
        mu_dlib=dl.mean(axis=0),
        mu_sface=sf.mean(axis=0),
    )

    idx = FaceIndex.load(index_path=npz_path, db_folder=db_dir)
    assert idx is not None
    assert idx.filenames == ("keep.jpg",)
    assert idx.genders == ["Female"]
    assert idx.engine_mode == "dual"

    # Legacy .npy fallback
    enc_path = tmp_path / "enc.npy"
    gen_path = tmp_path / "gen.npy"
    np.save(enc_path, {"keep2.jpg": np.ones(128, dtype=np.float64)})
    np.save(gen_path, {"keep2.jpg": "Male"})
    legacy_idx = FaceIndex.load(
        index_path=tmp_path / "missing.npz",
        encodings_path=enc_path,
        genders_path=gen_path,
        db_folder=db_dir,
    )
    assert legacy_idx is not None
    assert legacy_idx.filenames == ("keep2.jpg",)
    assert legacy_idx.genders == ["Male"]


def _build_test_app(tmp_path):
    dl_m, sf_m = _unit_vec(20), _unit_vec(21)
    dl_f, sf_f = _unit_vec(22), _unit_vec(23)
    dl_o, sf_o = _unit_vec(24), _unit_vec(25)

    dl_mat = np.vstack([dl_m, dl_f, dl_o])
    sf_mat = np.vstack([sf_m, sf_f, sf_o])
    mu_dl = dl_mat.mean(axis=0)
    mu_sf = sf_mat.mean(axis=0)
    fused = fuse_embeddings(dl_mat, sf_mat, mu_dlib=mu_dl, mu_sface=mu_sf)

    idx = FaceIndex(
        filenames=["male_star.jpg", "female_star.jpg", "other_star.jpg"],
        fused_encodings=fused,
        genders=["Male", "Female", "Female"],
        mu_dlib=mu_dl,
        mu_sface=mu_sf,
        engine_mode="dual",
    )

    fake_pipeline = MagicMock()
    fake_pipeline.has_yunet = True
    fake_pipeline.has_sface = True
    fake_pipeline.detect_primary_face.return_value = ((20, 120, 140, 20), None, 60.0)
    dummy_rgb = np.zeros((100, 100, 3), dtype=np.uint8)
    fake_pipeline.extract_features.return_value = (
        dl_m,
        sf_m,
        (10, 70, 70, 10),
        50.0,
        None,
        dummy_rgb,
    )

    fake_net = _appearance_net("Male")

    flask_app = app_module.create_app(
        {
            "TESTING": True,
            "MAX_CONTENT_LENGTH": 1024 * 1024,
            "DB_FOLDER": str(tmp_path),
            "FACE_INDEX": idx,
            "FACE_PIPELINE": fake_pipeline,
            "GENDER_NET": fake_net,
        }
    )
    return flask_app, fake_pipeline, dl_m, sf_m


def test_home_health_and_face_thumbnail_serving(tmp_path):
    # Create an oversized image >220KB to exercise thumbnail resizing + ETag cache
    big_img = Image.fromarray(
        np.random.default_rng(7).integers(0, 255, (900, 900, 3), dtype=np.uint8)
    )
    big_img.save(tmp_path / "male_star.jpg", format="JPEG", quality=98)

    flask_app, _, _, _ = _build_test_app(tmp_path)
    client = flask_app.test_client()

    home_resp = client.get("/")
    assert home_resp.status_code == 200
    html = home_resp.get_data(as_text=True)
    assert 'id="studioStage"' in html
    assert 'id="brandResetBtn"' in html
    assert 'id="modeStandardBtn"' in html
    assert 'id="modeCrossBtn"' in html
    assert 'id="scoreInfoBtn"' in html
    assert 'id="scoreInfoModal"' in html
    assert 'id="errorBannerTitle"' in html
    assert 'id="roastContainer"' not in html
    assert 'id="secretHoldBar"' not in html
    assert "bg-placeholder.jpg" not in html
    detail_js = (Path(__file__).resolve().parent.parent / "static/js/detailView.js").read_text(encoding="utf-8")
    assert "portrait_credit" not in detail_js.split("drawCosmosPoster", 1)[1]

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    h = health_resp.get_json()
    assert h["status"] == "ok"
    assert h["engine_mode"] == "dual"
    assert h["faces_indexed"] == 3

    # Allowlist check prevents path traversal or non-indexed files
    assert client.get("/face/../../app.py").status_code == 404
    assert client.get("/face/unknown.jpg").status_code == 404

    thumb_resp = client.get("/face/male_star.jpg")
    assert thumb_resp.status_code == 200
    assert thumb_resp.mimetype == "image/jpeg"
    etag = thumb_resp.headers.get("ETag")
    assert etag
    assert len(thumb_resp.data) < (tmp_path / "male_star.jpg").stat().st_size

    cached_resp = client.get("/face/male_star.jpg", headers={"If-None-Match": etag})
    assert cached_resp.status_code == 304

    # Wide banner image gets smart face-centered 4:5 portrait crop
    wide_img = Image.new("RGB", (800, 400), color=(90, 120, 150))
    wide_img.save(tmp_path / "female_star.jpg", format="JPEG")
    wide_resp = client.get("/face/female_star.jpg")
    assert wide_resp.status_code == 200
    with Image.open(io.BytesIO(wide_resp.data)) as cropped:
        assert cropped.size[0] < cropped.size[1]


def test_find_match_validation_and_error_cases(tmp_path):
    flask_app, fake_pipeline, _, _ = _build_test_app(tmp_path)
    client = flask_app.test_client()

    assert client.post("/find-match", data={}).status_code == 400
    assert (
        client.post(
            "/find-match",
            data={"file": (io.BytesIO(b"not an image"), "bad.jpg")},
            content_type="multipart/form-data",
        ).status_code
        == 400
    )

    big_bytes = b"\x00" * (1024 * 1024 + 500)
    assert (
        client.post(
            "/find-match",
            data={"file": (io.BytesIO(big_bytes), "huge.jpg")},
            content_type="multipart/form-data",
        ).status_code
        == 413
    )

    fake_pipeline.extract_features.return_value = None
    r_none = client.post(
        "/find-match",
        data={"file": (io.BytesIO(_make_jpeg_bytes()), "blank.jpg")},
        content_type="multipart/form-data",
    )
    assert r_none.status_code == 200
    assert r_none.get_json()["success"] is False


def test_find_match_normal_secret_and_concurrent(tmp_path):
    flask_app, _, _, _ = _build_test_app(tmp_path)
    client = flask_app.test_client()
    img_bytes = _make_jpeg_bytes()

    r_norm = client.post(
        "/find-match",
        data={"file": (io.BytesIO(img_bytes), "selfie.jpg"), "cross_gender": "false"},
        content_type="multipart/form-data",
    )
    assert r_norm.status_code == 200
    norm_data = r_norm.get_json()
    assert norm_data["success"] is True
    assert norm_data["matched_image_url"] == "/face/male_star.jpg"
    assert norm_data["match_percent"] == 100
    assert norm_data["cross_gender"] is False
    assert norm_data["match_group"] == "men"
    assert [item["matched_image_url"] for item in norm_data["top_matches"]] == ["/face/male_star.jpg"]
    assert "roast_message" not in norm_data
    assert "user_gender" not in norm_data

    r_cross = client.post(
        "/find-match",
        data={"file": (io.BytesIO(img_bytes), "selfie.jpg"), "cross_gender": "true"},
        content_type="multipart/form-data",
    )
    assert r_cross.status_code == 200
    cross_data = r_cross.get_json()
    assert cross_data["success"] is True
    assert cross_data["matched_image_url"] in ("/face/female_star.jpg", "/face/other_star.jpg")
    assert cross_data["cross_gender"] is True
    assert cross_data["match_group"] == "women"
    assert {item["matched_image_url"] for item in cross_data["top_matches"]} == {
        "/face/female_star.jpg", "/face/other_star.jpg",
    }
    assert "roast_message" not in cross_data

    def send_concurrent():
        with flask_app.test_client() as c:
            return c.post(
                "/find-match",
                data={"file": (io.BytesIO(img_bytes), "webcam_snapshot.jpg")},
                content_type="multipart/form-data",
            )

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: send_concurrent(), range(4)))
    for resp in results:
        assert resp.status_code == 200
        assert resp.get_json()["success"] is True


def test_uncertain_search_asks_for_a_clearer_photo_and_never_fetches_portraits(tmp_path):
    flask_app, _, _, _ = _build_test_app(tmp_path)
    index = flask_app.extensions["face_index"]
    index.filenames = tuple(f"https://example.org/{name}" for name in index.filenames)
    index.filename_to_idx = {name: i for i, name in enumerate(index.filenames)}
    classifier = MagicMock(spec=GenderClassifier)
    classifier.classify_with_embedding.return_value = ("Unknown", 0.51)
    flask_app.extensions["gender_net"] = classifier
    flask_app.config["TESTING"] = False
    with patch.object(app_module, "_fetch_remote_bytes") as fetch, patch.object(
        app_module, "extract_landmark_profile", return_value={"eye_brow": (0.5, 0.2, 0.3)}
    ):
        client = flask_app.test_client()
        for mode in ("false", "true"):
            response = client.post(
                "/find-match",
                data={
                    "file": (io.BytesIO(_make_jpeg_bytes()), "photo.jpg"),
                    "cross_gender": mode, "portrait_group": "women",
                },
            )
            result = response.get_json()
            assert result["success"] is False
            assert result["error_code"] == "clearer_photo_required"
            assert "front-facing photo" in result["error"]
        classifier.classify_with_embedding.return_value = ("Female", 0.10)
        response = client.post(
            "/find-match",
            data={"file": (io.BytesIO(_make_jpeg_bytes()), "photo.jpg"), "cross_gender": "true"},
        )
    fetch.assert_not_called()
    result = response.get_json()
    assert result["success"] is True
    assert result["cross_gender_applied"] is True
    assert result["match_group"] == "men"
    assert result["matched_image_url"].endswith("/male_star.jpg")
    reasons = result["top_matches"][0]["match_reasons"]
    assert [reason["trait"] for reason in reasons] == ["Overall facial resemblance"]


def test_degraded_503_when_index_missing():
    degraded_app = app_module.create_app(
        {
            "TESTING": True,
            "FACE_INDEX": None,
            "GENDER_NET": None,
        }
    )
    c = degraded_app.test_client()
    assert c.get("/health").status_code == 503
    assert (
        c.post(
            "/find-match",
            data={"file": (io.BytesIO(_make_jpeg_bytes()), "selfie.jpg")},
            content_type="multipart/form-data",
        ).status_code
        == 503
    )


def test_ingest_folder_and_build_index(tmp_path):
    import create_db

    src = tmp_path / "incoming"
    src.mkdir()
    Image.new("RGB", (100, 100), color=(90, 110, 130)).save(src / "face1.jpg")
    Image.new("RGB", (100, 100), color=(140, 120, 100)).save(src / "face2.jpg")

    db_dir = tmp_path / "db"
    imported = create_db.ingest_folder(str(src), str(db_dir))
    assert imported == 2

    v1 = _unit_vec(1)
    v2 = _unit_vec(2)
    fake_results = {
        "face1.jpg": ("face1.jpg", v1, _unit_vec(3), 0.99, 60.0),
        "face2.jpg": ("face2.jpg", v2, _unit_vec(4), 0.01, 62.0),
    }

    with patch("create_db.Pool") as pool_cls:
        pool_inst = pool_cls.return_value.__enter__.return_value
        pool_inst.imap_unordered.side_effect = lambda _fn, tasks, chunksize=32: [
            fake_results[t[0]] for t in tasks
        ]
        index_path = tmp_path / "face_index.npz"
        create_db.build_index(
            db_folder=str(db_dir),
            index_file=str(index_path),
            hnsw_file=str(tmp_path / "face_hnsw.bin"),
            legacy_encodings_file="",
            legacy_genders_file="",
            workers=1,
            dedup_threshold=0.90,
            build_ann=True,
        )

    idx = FaceIndex.load(
        index_path=index_path,
        hnsw_path=tmp_path / "face_hnsw.bin",
        db_folder=db_dir,
    )
    assert idx is not None
    assert len(idx) == 2
    assert set(idx.filenames) == {"face1.jpg", "face2.jpg"}


def test_gender_classifier_onnx_and_embedding_probe():
    from face_utils import GenderClassifier, fit_embedding_gender_probe

    clf = GenderClassifier()
    assert clf.has_onnx is True
    assert clf.is_loaded is True

    # Separable embeddings: Male near +e0, Female near -e0
    rng = np.random.default_rng(42)
    m_vecs = rng.normal(0.0, 0.05, (20, 256)).astype(np.float32)
    m_vecs[:, 0] += 1.0
    m_vecs /= np.linalg.norm(m_vecs, axis=1, keepdims=True)

    f_vecs = rng.normal(0.0, 0.05, (20, 256)).astype(np.float32)
    f_vecs[:, 0] -= 1.0
    f_vecs /= np.linalg.norm(f_vecs, axis=1, keepdims=True)

    mat = np.vstack([m_vecs, f_vecs])
    vis_probs = np.concatenate([np.full(20, 0.99), np.full(20, 0.01)]).astype(np.float32)
    w, bias = fit_embedding_gender_probe(mat, vis_probs)
    assert w is not None
    assert float(m_vecs[0] @ w + bias) > 1.0
    assert float(f_vecs[0] @ w + bias) < -1.0

    # Verify gender-neutralized projection aligns structural clones across genders
    idx = FaceIndex(
        filenames=["male_anchor.jpg", "female_match.jpg", "female_diff.jpg"],
        fused_encodings=np.vstack([m_vecs[0], f_vecs[0], f_vecs[1]]),
        genders=["Male", "Female", "Female"],
        gender_weights=w,
        gender_bias=bias,
    )
    matches = idx.cross_gender_matches(
        query_vec=m_vecs[0],
        user_gender="Male",
        db_folder="unused",
        gender_net=clf,
        top_k=2,
    )
    assert len(matches) == 2
    assert {f for _, f in matches} == {"female_match.jpg", "female_diff.jpg"}


def test_normal_matching_stays_in_group_and_low_light_clahe():
    q = _unit_vec(100, dim=256)
    opp_close = q + 0.05 * _unit_vec(101, dim=256)
    opp_close /= np.linalg.norm(opp_close)
    same_close = q + 0.06 * _unit_vec(102, dim=256)
    same_close /= np.linalg.norm(same_close)

    idx = FaceIndex(
        filenames=["female_near.jpg", "male_twin.jpg"],
        fused_encodings=np.vstack([opp_close, same_close]),
        genders=["Female", "Male"],
    )
    ranked = idx.best_matches(q, top_k=2, user_gender="Male")
    assert [filename for _, filename in ranked] == ["male_twin.jpg"]
    assert [filename for _, filename in idx.best_matches(q, top_k=2, user_gender="Female")] == [
        "female_near.jpg",
    ]

    dark_img = np.full((120, 120, 3), 25, dtype=np.uint8)
    bright_img = np.full((120, 120, 3), 220, dtype=np.uint8)
    bright_img[60:, :, :] = 90
    assert FacePipeline._enhance_low_light_rgb(dark_img, (10, 100, 100, 10)) is not None
    assert FacePipeline._enhance_low_light_rgb(bright_img, (10, 100, 100, 10)) is None


def test_gallery_group_conflicts_are_excluded_instead_of_relabeled():
    filenames = [f"https://example.org/portrait-{i}.jpg" for i in range(8)]
    idx = FaceIndex(
        filenames=filenames,
        fused_encodings=np.vstack([_unit_vec(300 + i, dim=256) for i in range(8)]),
        genders=["Female", "Male", "Female", "Female", "Male", "Female", "Male", "Unknown"],
        display_names=["A", "A", "B", "B", "B", "C", "C", "D"],
        source_genders={filenames[0]: "Male", filenames[2]: "Female"},
    )
    assert idx.genders == ["Unknown", "Male", "Female", "Female", "Unknown", "Unknown", "Unknown", "Unknown"]
    q = idx.encodings[0]
    assert {filename for _, filename in idx.matches_in_group(q, "Male", top_k=10)} == {filenames[1]}
    women = idx.matches_in_group(q, "Female", top_k=10)
    assert len(women) == 1
    assert women[0][1] in {filenames[2], filenames[3]}


def test_automatic_portrait_group_requires_confident_agreement():
    classifier = GenderClassifier.__new__(GenderClassifier)
    for visual, embedded, expected in (
        (0.92, 0.90, "Male"), (0.08, 0.11, "Female"),
        (0.56, 0.62, "Unknown"), (0.99, 0.30, "Unknown"),
    ):
        embedding_bias = np.log(embedded / (1.0 - embedded))
        with patch.object(classifier, "predict_male_prob", return_value=visual):
            group, _ = classifier.classify_with_embedding(
                np.zeros((2, 2, 3)), (0, 2, 2, 0),
                query_vec=np.array([1.0]), gender_weights=np.array([0.0]), gender_bias=embedding_bias,
            )
        assert group == expected


def test_automatic_matching_retries_a_second_crop_with_gallery_corroboration():
    classifier = GenderClassifier.__new__(GenderClassifier)
    classifier.has_onnx = True
    direct = MagicMock(return_value="Male")
    withheld = MagicMock(return_value="Female")
    for gallery, expected in ((direct, "Male"), (withheld, "Unknown")):
        with patch.object(classifier, "predict_male_prob", side_effect=[0.085, 0.996]) as predict:
            group, _ = classifier.classify_with_embedding(
                np.zeros((2, 2, 3)), (0, 2, 2, 0), yunet_row=np.ones(15),
                query_vec=np.array([1.0]), gender_weights=np.array([1.65]), gallery_group=gallery,
            )
        assert group == expected
        assert predict.call_count == 2
        gallery.assert_called_once()


def test_gallery_corroboration_requires_agreement_across_distinct_people():
    names = ["Repeated"] * 8 + [f"Person {i}" for i in range(7)]
    idx = FaceIndex(
        filenames=[f"portrait-{i}.jpg" for i in range(len(names))],
        fused_encodings=np.vstack([_unit_vec(500 + i, dim=256) for i in range(len(names))]),
        display_names=names,
        genders=["Male"] * 8 + ["Female"] * 7,
    )
    similarities = np.linspace(0.65, 0.31, len(names))
    assert idx.supported_gallery_group(similarities) == "Female"
    assert idx.supported_gallery_group(similarities * 0.8) == "Unknown"


def test_face_augmentation_keeps_the_primary_subject():
    pipeline = FacePipeline()
    rgb = np.full((120, 200, 3), 25, dtype=np.uint8)
    face_box = (12, 80, 92, 10)
    row = np.asarray([10, 12, 70, 80, 26, 36, 61, 37, 45, 56, 32, 72, 57, 73, 0.98], dtype=np.float32)
    original = row.copy()
    dlib_vec = _unit_vec(75)
    sface_vec = _unit_vec(76)
    with patch.object(pipeline, "detect_primary_face", return_value=(face_box, row, 90)) as detect, patch.object(
        pipeline, "_extract_single", return_value=(dlib_vec, sface_vec)
    ) as encode:
        result = pipeline.extract_features(rgb, use_flip_tta=True, enhance_lighting=True)

    assert result is not None
    assert result[2] == face_box
    detect.assert_called_once()
    assert [call.args[1] for call in encode.call_args_list] == [face_box, face_box, (12, 190, 92, 120)]
    mirrored = encode.call_args_list[-1].args[2]
    np.testing.assert_allclose(mirrored[4:14], [138, 37, 173, 36, 154, 56, 142, 73, 167, 72])
    np.testing.assert_array_equal(row, original)


def test_detector_relaxes_thresholds_without_another_forward_pass():
    pipeline = FacePipeline()
    pipeline.has_yunet = True
    rgb = np.zeros((120, 160, 3), dtype=np.uint8)
    detector = MagicMock()
    detector.detect.return_value = (1, np.asarray([[20, 30, 36, 42, *([0] * 10), 0.52]], dtype=np.float32))
    with patch.object(pipeline, "_get_yunet", return_value=detector):
        detected = pipeline.detect_primary_face(rgb, allow_hog_fallback=False)
    detector.detect.assert_called_once()
    assert detected is not None and detected[0] == (30, 56, 72, 20)


def test_standard_similarity_weights_normalized_branches():
    dlib = np.eye(128, dtype=np.float32)[:2]
    sface = np.eye(128, dtype=np.float32)[1::-1]
    index = FaceIndex(["dlib.jpg", "sface.jpg"], fuse_embeddings(dlib, sface))
    query = index.encode_query(dlib[0], sface[1])

    similarities, partial = index._query_similarities(query, sface_weight=0.56)
    assert partial is False
    np.testing.assert_allclose(similarities, [0.44, 0.56], atol=1e-6)

    query = index.encode_query(dlib[0], None)
    similarities, partial = index._query_similarities(query, sface_weight=0.56)
    assert partial is True
    np.testing.assert_allclose(similarities, [1.0, 0.0], atol=1e-6)

def test_remote_url_index_and_fetch_faces_parsers(tmp_path):
    import json
    import fetch_faces

    remote_url = "https://cdn.example.org/portraits/actor.jpg"
    dl = np.vstack([_unit_vec(1)])
    sf = np.vstack([_unit_vec(2)])
    npz_path = tmp_path / "face_index.npz"
    np.savez(
        npz_path,
        filenames=np.asarray([remote_url]),
        dlib_encodings=dl,
        sface_encodings=sf,
        genders=np.asarray(["Female"]),
    )
    # Remote URLs are kept even when db_folder is empty
    idx = FaceIndex.load(index_path=npz_path, db_folder=tmp_path)
    assert idx is not None
    assert idx.filenames == (remote_url,)

    fake_pipeline = MagicMock()
    fake_pipeline.extract_features.return_value = (
        dl[0],
        sf[0],
        (10, 70, 70, 10),
        50.0,
        None,
        np.zeros((100, 100, 3), dtype=np.uint8),
    )
    flask_app = app_module.create_app(
        {
            "TESTING": True,
            "DB_FOLDER": str(tmp_path),
            "FACE_INDEX": idx,
            "FACE_PIPELINE": fake_pipeline,
            "GENDER_NET": _appearance_net("Female"),
        }
    )
    c = flask_app.test_client()
    r = c.post(
        "/find-match",
        data={"file": (io.BytesIO(_make_jpeg_bytes()), "q.jpg")},
        content_type="multipart/form-data",
    )
    payload = r.get_json()
    assert payload["matched_image_url"] == remote_url
    assert payload["share_image_url"].startswith("/face-remote/0?v=")
    assert c.get("/face-remote/999").status_code == 404

    # Verify Wikimedia + HF parsers with mocked JSON payloads
    wiki_payload = {
        "query": {
            "pages": {
                "1": {"imageinfo": [{"mime": "image/jpeg", "thumburl": remote_url}]}
            }
        }
    }
    with patch("fetch_faces._http_get_json", return_value=wiki_payload):
        assert fetch_faces.list_wikimedia_category_urls("Indian actors", limit=10) == [remote_url]

    hf_payload = {"rows": [{"row": {"image": {"src": remote_url}}}]}
    with patch("fetch_faces._http_get_json", return_value=hf_payload):
        assert fetch_faces.list_huggingface_image_urls("ares1123/celebrity_dataset", limit=10) == [remote_url]

    manifest_path = tmp_path / "remote_faces.json"
    with patch("fetch_faces._http_get_bytes", return_value=_make_jpeg_bytes(200, 200)), patch(
        "fetch_faces.FacePipeline.detect_primary_face", return_value=((10, 90, 90, 10), None, 75.0)
    ):
        kept = fetch_faces.fetch_and_filter([remote_url], remote_manifest=str(manifest_path), workers=1)
    assert kept == [remote_url]
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == [remote_url]


def test_remote_only_mode_metadata_and_tree_discovery(tmp_path):
    import json
    import fetch_faces

    hf_url = "https://huggingface.co/datasets/AI-Solutions-KK/face_recognition_dataset/resolve/main/pins_Adriana%20Lima/img1.jpg"
    wiki_url = "https://upload.wikimedia.org/wikipedia/commons/thumb/1/12/Actor.jpg"
    dl = np.vstack([_unit_vec(10), _unit_vec(11), _unit_vec(12)])
    sf = np.vstack([_unit_vec(20), _unit_vec(21), _unit_vec(22)])
    npz_path = tmp_path / "face_index.npz"
    np.savez(
        npz_path,
        filenames=np.asarray(["local_only.jpg", hf_url, wiki_url]),
        display_names=np.asarray(["", "Adriana Lima", "Mammootty"]),
        sources=np.asarray(["Local", "Hugging Face · Celebrity Faces", "Wikimedia · Malayalam Cinema"]),
        dlib_encodings=dl,
        sface_encodings=sf,
        genders=np.asarray(["Male", "Female", "Male"]),
    )

    idx = FaceIndex.load(index_path=npz_path, remote_only=True)
    assert idx is not None
    assert idx.filenames == (hf_url, wiki_url)
    assert idx.display_names == ("Adriana Lima", "Mammootty")

    fake_pipeline = MagicMock()
    fake_pipeline.has_yunet = True
    fake_pipeline.has_sface = True
    # Query matches wiki_url (index 1 in remote_only idx)
    fake_pipeline.extract_features.return_value = (
        dl[2],
        sf[2],
        (10, 70, 70, 10),
        50.0,
        None,
        np.zeros((100, 100, 3), dtype=np.uint8),
    )
    flask_app = app_module.create_app(
        {
            "TESTING": True,
            "REMOTE_ONLY_DB": True,
            "FACE_INDEX": idx,
            "FACE_PIPELINE": fake_pipeline,
            "GENDER_NET": _appearance_net("Male"),
        }
    )
    client = flask_app.test_client()

    health_json = client.get("/health").get_json()
    assert health_json["remote_entries"] == 2
    assert health_json["local_entries"] == 0
    assert health_json["remote_only"] is True
    assert health_json["named_people"] == 2
    assert "indexed portraits" in client.get("/").get_data(as_text=True)

    res = client.post(
        "/find-match",
        data={"file": (io.BytesIO(_make_jpeg_bytes()), "selfie.jpg")},
        content_type="multipart/form-data",
    ).get_json()
    assert res["success"] is True
    # Wikimedia URLs route through /face-remote/<idx> to bypass browser 429 limits; HF serves CDN URL directly
    assert res["matched_image_url"].startswith("/face-remote/1?v=")
    assert res["share_image_url"] == res["matched_image_url"]
    assert client.get("/face-remote/1?v=previous-index-entry").status_code == 404
    assert res["matched_name"] == "Mammootty"
    hf_item = client.post(
        "/find-match",
        data={"file": (io.BytesIO(_make_jpeg_bytes()), "selfie.jpg"), "cross_gender": "true"},
    ).get_json()["top_matches"][0]
    assert hf_item["matched_image_url"] == hf_url
    assert hf_item["share_image_url"].startswith("/face-remote/0?v=")

    # Neither matching mode should fetch gallery images to return a result.
    with patch("app._fetch_remote_bytes", side_effect=AssertionError("unexpected portrait fetch")) as fetch:
        for mode in ("false", "true"):
            response = client.post(
                "/find-match",
                data={
                    "file": (io.BytesIO(_make_jpeg_bytes()), "selfie.jpg"),
                    "cross_gender": mode,
                },
            ).get_json()
            assert response["success"] is True
            assert response["preview_jpeg_base64"]
            assert response["cross_gender_applied"] is (mode == "true")
        fetch.assert_not_called()

    assert fetch_faces._clean_celebrity_name("pins_scarlett johansson") == "Scarlett Johansson"
    assert fetch_faces._clean_celebrity_name("Category:Kiara Advani") == "Kiara Advani"
    assert fetch_faces._clean_celebrity_name("Q123456") == ""

    # Verify Wikidata SPARQL batch resolver and LFW CSV celebrity loader (mocked)
    sparql_json = {
        "results": {
            "bindings": [
                {
                    "personLabel": {"value": "Keanu Reeves"},
                    "img": {"value": "http://commons.wikimedia.org/wiki/Special:FilePath/Keanu_Reeves.jpg"},
                },
                {
                    "personLabel": {"value": "Q999999"},
                    "img": {"value": "http://commons.wikimedia.org/wiki/Special:FilePath/Unknown.jpg"},
                },
            ]
        }
    }
    commons_batch = {
        "query": {
            "pages": {
                "1": {
                    "title": "File:Keanu Reeves.jpg",
                    "imageinfo": [{"mime": "image/jpeg", "thumburl": wiki_url}],
                }
            }
        }
    }
    with patch("urllib.request.urlopen") as mock_open, patch(
        "fetch_faces._http_get_json", return_value=commons_batch
    ):
        mock_open.return_value.__enter__.return_value.read.return_value = json.dumps(sparql_json).encode("utf-8")
        wd_recs = fetch_faces.list_wikidata_celebrity_records("SELECT *", source_label="Wikidata", limit=5)
    assert wd_recs == [{"url": wiki_url, "name": "Keanu Reeves", "source": "Wikidata"}]

    lfw_csv = b"file_name,label,label_name,identity,image_num,source_filename\nimages/000/AJ_Cook_0001.jpg,0,AJ_Cook,AJ_Cook,1,AJ_Cook_0001.jpg\n"
    with patch("fetch_faces._http_get_bytes", return_value=lfw_csv):
        lfw_recs = fetch_faces.list_lfw_celebrity_records(limit=5, per_person_limit=1)
    assert lfw_recs[0]["name"] == "AJ Cook"
    assert lfw_recs[0]["url"].endswith("/train/images/000/AJ_Cook_0001.jpg")

    tree_root = [{"type": "directory", "path": "pins_Adriana Lima"}]
    tree_sub = [{"type": "file", "path": "pins_Adriana Lima/img1.jpg"}]
    with patch(
        "fetch_faces._http_get_json_with_headers",
        return_value=(tree_root, {}),
    ), patch("fetch_faces._http_get_json", return_value=tree_sub):
        recs = fetch_faces.list_huggingface_tree_records(
            "AI-Solutions-KK/face_recognition_dataset",
            per_dir_limit=2,
            total_limit=5,
            name_from_parent=True,
        )
    assert recs[0]["name"] == "Adriana Lima"
    assert recs[0]["url"].startswith("https://huggingface.co/datasets/AI-Solutions-KK/")

    manifest = tmp_path / "structured.json"
    with patch("fetch_faces._http_get_bytes", return_value=_make_jpeg_bytes(220, 220)), patch(
        "fetch_faces._is_dominant_single_face", return_value=(True, ((10, 90, 90, 10), None, 75.0))
    ):
        saved = fetch_faces.fetch_and_filter_records(recs, str(manifest), workers=1, replace_manifest=True)
    assert len(saved) == 1
    assert json.loads(manifest.read_text(encoding="utf-8"))[0]["name"] == "Adriana Lima"

    # Distinct person-name deduplication prevents repeating the same celebrity in Top-3
    m1 = _unit_vec(30, dim=256)
    m2 = _unit_vec(31, dim=256)
    m3 = _unit_vec(32, dim=256)
    dup_name_idx = FaceIndex(
        filenames=["https://cdn.example.org/a1.jpg", "https://cdn.example.org/a2.jpg", "https://cdn.example.org/b1.jpg"],
        fused_encodings=np.vstack([m1, m2, m3]),
        display_names=["Megan Fox", "Megan Fox", "Emma Stone"],
        genders=["Female", "Female", "Female"],
    )
    distinct = dup_name_idx.best_matches(m1, top_k=3, diversity_threshold=0.95)
    assert [f for _, f in distinct] == ["https://cdn.example.org/a1.jpg", "https://cdn.example.org/b1.jpg"]


def test_single_branch_rescue_landmark_explanations_and_automatic_cross_gender(tmp_path):
    from face_utils import compare_landmark_profiles

    dl_1, sf_1 = _unit_vec(40), _unit_vec(41)
    dl_2, sf_2 = _unit_vec(42), _unit_vec(43)
    dl_mat = np.vstack([dl_1, dl_2])
    sf_mat = np.vstack([sf_1, sf_2])
    mu_dl, mu_sf = dl_mat.mean(axis=0), sf_mat.mean(axis=0)
    fused = fuse_embeddings(dl_mat, sf_mat, mu_dlib=mu_dl, mu_sface=mu_sf)

    idx = FaceIndex(
        filenames=["https://cdn.example.org/c1.jpg", "https://cdn.example.org/c2.jpg"],
        fused_encodings=fused,
        display_names=["Keanu Reeves", "Emily Blunt"],
        genders=["Male", "Female"],
        mu_dlib=mu_dl,
        mu_sface=mu_sf,
    )

    # Single-branch rescue: even if dlib_vec is None, encode_query uses SFace cleanly
    q_sface_only = idx.encode_query(None, sf_1)
    assert q_sface_only is not None and q_sface_only.shape == (256,)
    top = idx.best_matches(q_sface_only, top_k=2, diversity_threshold=0.99)
    assert top[0][1] == "https://cdn.example.org/c1.jpg"

    # Landmark region profile comparator produces sorted reasons with bounded percentages
    u_prof = {"eye_brow": (0.45, 0.22, 0.30), "jaw_shape": (1.15, 0.72, 0.26), "nose_mid": (0.38, 0.44), "mouth_lower": (0.55, 0.26, 0.65)}
    c_prof = {"eye_brow": (0.45, 0.22, 0.31), "jaw_shape": (1.28, 0.85, 0.35), "nose_mid": (0.39, 0.45), "mouth_lower": (0.56, 0.27, 0.66)}
    regions = compare_landmark_profiles(u_prof, c_prof)
    assert len(regions) == 4
    assert regions[0]["region"] == "eye_brow"
    assert regions[-1]["region"] == "jaw_shape"
    nose = next(region for region in regions if region["region"] == "nose_mid")
    assert nose["pct"] == round((0.38 / 0.39 + 0.44 / 0.45) * 50, 1)

    expl = idx.explain_match(
        filename="https://cdn.example.org/c1.jpg",
        match_percent=91,
        rank=1,
        user_profile=u_prof,
        cand_profile=c_prof,
        extract_diag={"lighting_boosted": True, "roll_leveled": True},
    )
    assert "Keanu Reeves" in expl["reason_summary"]
    assert len(expl["match_reasons"]) == 4
    assert "jaw & face contour" in expl["difference_note"].lower()
    assert "low-light contrast boost" in expl["photo_note"]

    fake_pipeline = MagicMock()
    fake_pipeline.has_yunet = True
    fake_pipeline.has_sface = True
    fake_pipeline.get_last_diagnostics.return_value = {"border_padded": True}
    fake_pipeline.extract_features.return_value = (
        dl_1,
        None,
        (10, 70, 70, 10),
        50.0,
        None,
        np.zeros((100, 100, 3), dtype=np.uint8),
    )
    flask_app = app_module.create_app(
        {
            "TESTING": True,
            "REMOTE_ONLY_DB": True,
            "FACE_INDEX": idx,
            "FACE_PIPELINE": fake_pipeline,
            "GENDER_NET": _appearance_net("Female"),
        }
    )
    res = flask_app.test_client().post(
        "/find-match",
        data={
            "file": (io.BytesIO(_make_jpeg_bytes()), "ambiguous.jpg"),
            "cross_gender": "true",
        },
        content_type="multipart/form-data",
    ).get_json()
    assert res["success"] is True
    assert res["reason_summary"]
    assert res["score_breakdown"]["formula"] == "Cosine of facial geometry"
    assert "appearance_weight" not in res["score_breakdown"]
    assert [reason["trait"] for reason in res["match_reasons"]] == ["Overall facial resemblance"]
    assert res["top_matches"][0]["difference_note"]
    assert "tight-crop border padding" in res["photo_note"]


def test_gallery_endpoint_and_custom_top_k():
    dl = np.vstack([_unit_vec(60 + i) for i in range(6)])
    sf = np.vstack([_unit_vec(80 + i) for i in range(6)])
    mu_dl, mu_sf = dl.mean(axis=0), sf.mean(axis=0)
    fused = fuse_embeddings(dl, sf, mu_dlib=mu_dl, mu_sface=mu_sf)

    idx = FaceIndex(
        filenames=[f"https://cdn.example.org/p{i}.jpg" for i in range(6)],
        fused_encodings=fused,
        display_names=["Dev Patel", "Adriana Lima", "Keanu Reeves", "Emily Blunt", "Neil Armstrong", "Dev Patel"],
        sources=["Wikidata · UK Film Stars"] * 6,
        genders=["Male", "Female", "Male", "Female", "Male", "Male"],
        mu_dlib=mu_dl,
        mu_sface=mu_sf,
    )
    fake_pipeline = MagicMock()
    fake_pipeline.has_yunet = True
    fake_pipeline.has_sface = True
    fake_pipeline.extract_features.return_value = (
        dl[0], sf[0], (10, 70, 70, 10), 50.0, None, np.zeros((100, 100, 3), dtype=np.uint8)
    )
    flask_app = app_module.create_app({
        "TESTING": True,
        "REMOTE_ONLY_DB": True,
        "FACE_INDEX": idx,
        "FACE_PIPELINE": fake_pipeline,
        "GENDER_NET": _appearance_net("Male"),
    })
    c = flask_app.test_client()

    g = c.get("/gallery?limit=3&offset=0").get_json()
    assert g["total"] == 5
    assert len(g["items"]) == 3

    filtered = c.get("/gallery?q=keanu").get_json()
    assert filtered["total"] == 1
    assert filtered["items"][0]["name"] == "Keanu Reeves"

    matched = c.post(
        "/find-match",
        data={"file": (io.BytesIO(_make_jpeg_bytes()), "selfie.jpg"), "top_k": "2"},
        content_type="multipart/form-data",
    ).get_json()
    assert matched["success"] is True
    assert len(matched["top_matches"]) == 2


def test_indian_gallery_mixes_industries_and_keeps_attribution():
    urls = [f"https://example.org/portrait-{i}.jpg" for i in range(5)]
    collection = {
        urls[3]: {
            "name": "Kannada Artist",
            "source_page": "https://commons.wikimedia.org/wiki/File:Portrait.jpg",
            "artist": "Portrait Photographer",
            "wikidata_id": "Q123",
            "industry": "Kannada",
            "aliases": ["Former Stage Name"],
            "license": "CC BY 4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
        },
    }
    index = FaceIndex(
        filenames=urls,
        fused_encodings=np.eye(5, 256, dtype=np.float32),
        display_names=["Telugu Artist A", "Telugu Artist B", "Kannada Artist", "Kannada Artist", "Global Artist"],
        sources=["Wikimedia · Telugu Cinema"] * 2 + ["Global", "Wikimedia · Kannada Cinema", "Global"],
        quality_scores=[100, 90, 200, 80, 60],
    )
    with patch.object(app_module, "load_bundled_portraits", return_value=collection):
        app = app_module.create_app({
            "TESTING": True, "FACE_INDEX": index, "FACE_PIPELINE": MagicMock(), "GENDER_NET": None,
        })
    client = app.test_client()

    items = client.get("/gallery").get_json()["items"]
    assert [item["id"] for item in items] == [3, 0, 1, 4]
    assert [item["indian"] for item in items] == [True, True, True, False]
    assert items[0]["source_url"] == collection[urls[3]]["source_page"]
    assert client.get("/gallery?q=former+stage+name").get_json()["items"] == [items[0]]
    credits = client.get("/portrait-credits").get_data(as_text=True)
    assert 'id="q123"' in credits
    assert "Portrait Photographer" in credits
    assert collection[urls[3]]["license_url"] in credits


def test_human_only_face_validation_rejects_animals_and_non_humans(tmp_path):
    import cv2

    pipeline = FacePipeline()
    assert pipeline.has_yunet is True

    valid_human_row = np.asarray(
        [10, 12, 70, 80, 26, 36, 61, 37, 45, 56, 32, 72, 57, 73, 0.94], dtype=np.float32
    )
    assert pipeline._has_plausible_human_geometry((12, 80, 92, 10), valid_human_row) is True

    # Reject distorted / animal-snout landmark geometry (tiny eye separation or inverted nose)
    animal_snout_row = np.asarray(
        [10, 12, 70, 80, 42, 36, 46, 36, 45, 72, 34, 80, 56, 80, 0.95], dtype=np.float32
    )
    assert pipeline._has_plausible_human_geometry((12, 80, 92, 10), animal_snout_row) is False
    inverted_row = np.asarray(
        [10, 12, 70, 80, 26, 56, 61, 56, 45, 36, 32, 72, 57, 73, 0.95], dtype=np.float32
    )
    assert pipeline._has_plausible_human_geometry((12, 80, 92, 10), inverted_row) is False

    dummy = np.zeros((120, 120, 3), dtype=np.uint8)
    assert pipeline.is_human_face(dummy, (12, 80, 92, 10), valid_human_row) is True

    # Borderline / animal-like YuNet scores (e.g. cat/dog/macaque) must pass human HOG check
    borderline_row = valid_human_row.copy()
    borderline_row[14] = 0.89
    with patch.object(pipeline, "_hog_confirmation_score", return_value=-0.12):
        assert pipeline.is_human_face(dummy, (12, 80, 92, 10), borderline_row) is False

    clahe_boosted_macaque = valid_human_row.copy()
    clahe_boosted_macaque[14] = 0.903
    with patch.object(pipeline, "_hog_confirmation_score", return_value=-0.07):
        assert (
            pipeline.is_human_face(
                dummy, (12, 80, 92, 10), clahe_boosted_macaque, direct_accept_conf=0.935
            )
            is False
        )

    low_conf_human = valid_human_row.copy()
    low_conf_human[14] = 0.82
    with patch.object(pipeline, "_hog_confirmation_score", return_value=0.78):
        assert pipeline.is_human_face(dummy, (12, 80, 92, 10), low_conf_human) is True

    # Real pipeline: accept bundled real human portrait, reject synthetic non-human faces
    mae_rgb = load_image_rgb("static/studio/sample-mae-jemison.jpg", max_dimension=800)
    mae_res = pipeline.extract_features(
        mae_rgb, compute_dlib=False, use_flip_tta=False, try_rotations=True, enhance_lighting=True
    )
    assert mae_res is not None

    oval = np.full((300, 300, 3), 220, dtype=np.uint8)
    cv2.ellipse(oval, (150, 150), (65, 85), 0, 0, 360, (140, 110, 95), -1)
    cv2.circle(oval, (128, 132), 7, (30, 25, 20), -1)
    cv2.circle(oval, (172, 132), 7, (30, 25, 20), -1)
    cv2.line(oval, (150, 138), (150, 165), (90, 65, 55), 4)
    cv2.line(oval, (132, 185), (168, 185), (90, 40, 40), 5)
    assert (
        pipeline.extract_features(
            oval, compute_dlib=True, use_flip_tta=True, try_rotations=True, enhance_lighting=True
        )
        is None
    )

    buf = io.BytesIO()
    Image.fromarray(oval).save(buf, format="JPEG")
    buf.seek(0)
    flask_app, _, _, _ = _build_test_app(tmp_path)
    flask_app.extensions["face_pipeline"] = pipeline
    resp = flask_app.test_client().post(
        "/find-match",
        data={"file": (buf, "nonhuman.jpg")},
        content_type="multipart/form-data",
    )
    payload = resp.get_json()
    assert resp.status_code == 200
    assert payload["success"] is False
    assert "human face" in payload["error"].lower()


def test_doppelganger_calibration_low_ram_neutral_and_p21_genders(tmp_path):
    import json
    import create_db
    import fetch_faces
    from face_utils import fit_embedding_gender_probe

    assert cosine_to_percent(0.42) == 71
    assert cosine_to_percent(0.55) > cosine_to_percent(0.42) > cosine_to_percent(0.25)

    # Zero-matrix neutral projection matches explicit neutral projection cleanly
    rng = np.random.default_rng(7)
    m_vecs = rng.normal(0.0, 0.08, (15, 256)).astype(np.float32)
    m_vecs[:, 0] += 1.0
    m_vecs /= np.linalg.norm(m_vecs, axis=1, keepdims=True)
    f_vecs = rng.normal(0.0, 0.08, (15, 256)).astype(np.float32)
    f_vecs[:, 0] -= 1.0
    f_vecs /= np.linalg.norm(f_vecs, axis=1, keepdims=True)
    mat = np.vstack([m_vecs, f_vecs])
    w, bias = fit_embedding_gender_probe(mat, np.concatenate([np.full(15, 0.99), np.full(15, 0.01)]))
    idx = FaceIndex(
        filenames=[f"p{i}.jpg" for i in range(30)],
        fused_encodings=mat,
        genders=["Male"] * 15 + ["Female"] * 15,
        gender_weights=w,
        gender_bias=bias,
    )
    assert not hasattr(idx, "neutral_encodings")
    sims, _ = idx._query_similarities(m_vecs[0], neutral=True)
    g_u = w / np.linalg.norm(w)
    explicit_mat = mat - (mat @ g_u)[:, None] * g_u[None, :]
    explicit_mat /= np.linalg.norm(explicit_mat, axis=1, keepdims=True)
    q_n = m_vecs[0] - float(m_vecs[0] @ g_u) * g_u
    q_n /= np.linalg.norm(q_n)
    np.testing.assert_allclose(sims, explicit_mat @ q_n, atol=1e-5)

    # Wikidata P21 gender parsing & create_db metadata fallback rescue
    sparql_json = {
        "results": {
            "bindings": [
                {
                    "personLabel": {"value": "Deepika Padukone"},
                    "img": {"value": "http://commons.wikimedia.org/wiki/Special:FilePath/Deepika.jpg"},
                    "gender": {"value": "http://www.wikidata.org/entity/Q6581072"},
                },
            ]
        }
    }
    commons_batch = {
        "query": {
            "pages": {
                "1": {
                    "title": "File:Deepika.jpg",
                    "imageinfo": [{"mime": "image/jpeg", "thumburl": "https://cdn.example.org/d.jpg"}],
                }
            }
        }
    }
    with patch("urllib.request.urlopen") as mock_open, patch(
        "fetch_faces._http_get_json", return_value=commons_batch
    ):
        mock_open.return_value.__enter__.return_value.read.return_value = json.dumps(sparql_json).encode("utf-8")
        wd = fetch_faces.list_wikidata_celebrity_records("SELECT *", source_label="Wikidata", limit=5)
    assert wd == [{"url": "https://cdn.example.org/d.jpg", "name": "Deepika Padukone", "source": "Wikidata", "gender": "Female"}]

    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps(wd), encoding="utf-8")
    meta, genders_map = create_db._load_manifest_metadata(str(manifest))
    assert genders_map == {"https://cdn.example.org/d.jpg": "Female"}


def test_exact_score_calculation_monotonic_and_landmarks(tmp_path):
    # Higher quality_score on a lower-similarity candidate must never invert ranking
    q_dl, q_sf = _unit_vec(150), _unit_vec(151)
    dl_best = _unit_vec(152) * 0.25 + q_dl * 0.95
    dl_best /= np.linalg.norm(dl_best)
    sf_best = _unit_vec(153) * 0.25 + q_sf * 0.95
    sf_best /= np.linalg.norm(sf_best)

    dl_mid = _unit_vec(154) * 0.45 + q_dl * 0.85
    dl_mid /= np.linalg.norm(dl_mid)
    sf_mid = _unit_vec(155) * 0.45 + q_sf * 0.85
    sf_mid /= np.linalg.norm(sf_mid)

    dl_low = _unit_vec(156) * 0.70 + q_dl * 0.65
    dl_low /= np.linalg.norm(dl_low)
    sf_low = _unit_vec(157) * 0.70 + q_sf * 0.65
    sf_low /= np.linalg.norm(sf_low)

    dl_mat = np.vstack([dl_low, dl_mid, dl_best])
    sf_mat = np.vstack([sf_low, sf_mid, sf_best])
    fused = fuse_embeddings(dl_mat, sf_mat)
    idx = FaceIndex(
        filenames=[
            "https://cdn.example.org/low_sharp.jpg",
            "https://cdn.example.org/mid_med.jpg",
            "https://cdn.example.org/best_soft.jpg",
        ],
        fused_encodings=fused,
        display_names=["Star C", "Star B", "Star A"],
        genders=["Female", "Female", "Female"],
        quality_scores=[220.0, 90.0, 15.0],
    )

    fake_pipeline = MagicMock()
    fake_pipeline.has_yunet = True
    fake_pipeline.has_sface = True
    fake_pipeline.detect_primary_face.return_value = ((10, 70, 70, 10), None, 75.0)
    fake_pipeline.extract_features.return_value = (
        q_dl, q_sf, (10, 70, 70, 10), 75.0, None, np.zeros((100, 100, 3), dtype=np.uint8)
    )
    fake_net = MagicMock()
    fake_net.forward.return_value = np.array([[0.05, 0.95]])

    flask_app = app_module.create_app({
        "TESTING": True,
        "REMOTE_ONLY_DB": True,
        "FACE_INDEX": idx,
        "FACE_PIPELINE": fake_pipeline,
        "GENDER_NET": fake_net,
    })
    c = flask_app.test_client()
    r1 = c.post("/find-match", data={"file": (io.BytesIO(_make_jpeg_bytes()), "q.jpg"), "top_k": "3"}).get_json()
    r2 = c.post("/find-match", data={"file": (io.BytesIO(_make_jpeg_bytes()), "q.jpg"), "top_k": "3"}).get_json()
    assert r1["top_matches"] == r2["top_matches"]
    assert [m["display_name"] for m in r1["top_matches"]] == ["Star A", "Star B", "Star C"]
    scores = [m["match_score"] for m in r1["top_matches"]]
    pcts = [m["match_percent"] for m in r1["top_matches"]]
    assert all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))
    assert all(pcts[i] >= pcts[i + 1] for i in range(len(pcts) - 1))

    # Exact weighted cosine math matches branch components
    bd = r1["top_matches"][0]["score_breakdown"]
    assert bd["geometry_weight"] == 0.40
    assert bd["appearance_weight"] == 0.60
    reconstructed = bd["geometry_weight"] * bd["geometry_cosine"] + bd["appearance_weight"] * bd["appearance_cosine"]
    assert abs(reconstructed - bd["combined_cosine"]) <= 1e-6
    assert all(m["match_percent"] == cosine_to_percent(m["match_score"]) for m in r1["top_matches"])

    # Higher photo quality must never promote a lower cosine.
    near = np.array([0.50, 0.500001, 0.49], dtype=np.float32)
    ranked = idx.matches_in_group(idx.encodings[0], "Female", top_k=3, similarities=near)
    assert ranked[0][1] == idx.filenames[1]

    # On-demand landmark comparison resolves 4 region traits cleanly
    u_prof = {"eye_brow": [0.45, 0.22, 0.30], "jaw_shape": [1.15, 0.72, 0.26], "nose_mid": [0.38, 0.44], "mouth_lower": [0.55, 0.26, 0.65]}
    c_prof = {"eye_brow": (0.45, 0.22, 0.31), "jaw_shape": (1.28, 0.85, 0.35), "nose_mid": (0.39, 0.45), "mouth_lower": (0.56, 0.27, 0.66)}
    with patch("app._fetch_remote_bytes", return_value=_make_jpeg_bytes(220, 220)), patch(
        "app.extract_landmark_profile", return_value=c_prof
    ):
        lm_res = c.post(
            "/match-landmarks",
            json={"entry_id": 2, "entry_version": r1["top_matches"][0]["entry_version"],
                  "match_percent": pcts[0], "rank": 1, "user_profile": u_prof},
        ).get_json()
    assert lm_res["success"] is True
    assert lm_res["has_landmarks"] is True
    assert len(lm_res["match_reasons"]) == 4
    assert c.post("/match-landmarks", json={"entry_id": 2, "entry_version": "old-portrait"}).status_code == 404




