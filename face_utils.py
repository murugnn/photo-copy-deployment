"""Dual-Engine Fusion (YuNet + SFace & dlib), InsightFace ONNX + Embedding Gender Consensus, and scalable vector index."""

from __future__ import annotations

import json
import logging
import os
import threading
import unicodedata
from pathlib import Path
from typing import BinaryIO, Sequence

import cv2
import face_recognition
import numpy as np
from PIL import Image, ImageOps

try:
    import hnswlib  # type: ignore
except ImportError:  # pragma: no cover
    hnswlib = None

logger = logging.getLogger(__name__)

DB_FOLDER = os.path.join("static", "generic_face_database")
DB_STATIC_PATH = "generic_face_database"
PORTRAIT_FOLDER = Path(__file__).resolve().parent / "static" / "portraits"

INDEX_FILE = "face_index.npz"
HNSW_FILE = "face_hnsw.bin"
ENCODINGS_FILE = "face_encodings.npy"
GENDERS_FILE = "face_genders.npy"

YUNET_MODEL_PATH = os.path.join("models", "yunet_final.onnx")
SFACE_MODEL_PATH = os.path.join("models", "face_recognition_sface_2021dec.onnx")
GENDER_ONNX_PATH = os.path.join("models", "genderage.onnx")
GENDER_MODEL_PATH = os.path.join("models", "gender_deploy.prototxt")
GENDER_WEIGHTS_PATH = os.path.join("models", "gender_net.caffemodel")

GENDER_LIST = ("Male", "Female")
GENDER_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)
SUPPORTED_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif")

# InsightFace standard 5-point alignment template scaled to 96x96
ARC_96_REF = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
) * (96.0 / 112.0)

DEFAULT_MAX_IMAGE_DIM = 1280
MAX_IMAGE_PIXELS = 36_000_000
DEFAULT_W_DLIB = 0.60
DEFAULT_W_SFACE = 0.40
ANN_THRESHOLD_COUNT = 25000


def load_bundled_portraits() -> dict[str, dict]:
    """Return the source URL and attribution for each shipped portrait."""
    portraits = {}
    for manifest in (PORTRAIT_FOLDER / "manifest.json", PORTRAIT_FOLDER / "india" / "manifest.json"):
        if manifest.is_file():
            with manifest.open(encoding="utf-8") as stream:
                portraits.update((record["url"], record) for record in json.load(stream))
    return portraits


def _l2_normalize(arr: np.ndarray, axis: int = -1) -> np.ndarray:
    norm = np.linalg.norm(arr, axis=axis, keepdims=True)
    return arr / np.maximum(norm, 1e-9)


def cosine_to_percent(sim: float, cross_gender: bool = False) -> int:
    """
    Maps a mean-centered Dual-Engine cosine similarity in [-1, 1]
    to an illustrative resemblance score in [15, 100].
    """
    if sim >= 0.95:
        return 100
    floor = 42.0 if cross_gender else 35.0
    if sim <= 0.0:
        return int(max(15, round(floor + sim * 25.0)))
    cap = 0.85 if cross_gender else 0.95
    norm = min(1.0, sim / cap)
    pct = floor + (99.0 - floor) * (norm ** 0.56)
    return int(round(min(99.0, max(15.0, pct))))


def legacy_distance_to_percent(dist: float) -> int:
    """Fallback percentage curve when using legacy raw dlib L2 distances."""
    if dist <= 0.0:
        return 100
    norm = min(1.0, max(0.0, (0.62 - dist) / (0.62 - 0.30)))
    return int(round(40.0 + (norm ** 0.58) * 59.0))


def load_image_rgb(
    source: str | os.PathLike[str] | BinaryIO,
    max_dimension: int | None = DEFAULT_MAX_IMAGE_DIM,
) -> np.ndarray:
    """
    Loads an image (path or binary stream) into a contiguous RGB uint8 array.
    Applies EXIF transpose and optionally downscales oversized images.
    """
    with Image.open(source) as img:
        if img.width * img.height > MAX_IMAGE_PIXELS:
            raise ValueError("Image dimensions exceed the 36 megapixel limit.")
        if max_dimension and img.format == "JPEG":
            scale = max_dimension / max(img.size)
            if scale < 1:
                img.draft("RGB", (max(1, int(img.width * scale)), max(1, int(img.height * scale))))
        img = ImageOps.exif_transpose(img)
        if img.mode != "RGB":
            img = img.convert("RGB")
        if max_dimension and max(img.size) > max_dimension:
            resampling = getattr(Image, "Resampling", Image).LANCZOS
            img.thumbnail((max_dimension, max_dimension), resampling)
        return np.ascontiguousarray(img, dtype=np.uint8)


def crop_portrait(image: Image.Image, face_box: tuple[int, int, int, int] | None) -> Image.Image:
    """Frame the detected face and shoulders without stretching the source."""
    width, height = image.size
    max_height = min(height, width / 0.8)
    if face_box is None:
        crop_height = max_height
        center_x, center_y = width / 2, height * 0.44
    else:
        top, right, bottom, left = face_box
        crop_height = min(max_height, max((bottom - top) * 2.05, (right - left) * 1.9))
        center_x, center_y = (left + right) / 2, (top + bottom) / 2
    crop_height = max(1, round(crop_height))
    crop_width = max(1, round(crop_height * 0.8))
    x = max(0, min(width - crop_width, round(center_x - crop_width / 2)))
    y = max(0, min(height - crop_height, round(center_y - crop_height * 0.42)))
    return image.crop((x, y, x + crop_width, y + crop_height))


class GenderClassifier:
    """
    High-accuracy, thread-safe gender classifier powered by:
    1) InsightFace `genderage.onnx` (5-point landmark affine alignment + Flip-TTA)
    2) Optional 256-D Embedding-Space Logistic Consensus
    Falls back cleanly to padded Caffe `gender_net` if `genderage.onnx` is absent.
    """

    def __init__(
        self,
        onnx_path: str = GENDER_ONNX_PATH,
        caffe_weights: str = GENDER_WEIGHTS_PATH,
        caffe_model: str = GENDER_MODEL_PATH,
    ) -> None:
        self.onnx_path = onnx_path
        self.caffe_weights = caffe_weights
        self.caffe_model = caffe_model
        self.has_onnx = os.path.exists(onnx_path)
        self.has_caffe = os.path.exists(caffe_weights) and os.path.exists(caffe_model)
        self._tls = threading.local()

        if self.has_onnx:
            logger.info("Using InsightFace ONNX gender model (%s).", onnx_path)
        elif self.has_caffe:
            logger.info("ONNX gender model missing; falling back to Caffe gender model.")
        else:
            logger.warning("No gender model found; gender detection disabled.")

    @property
    def is_loaded(self) -> bool:
        return self.has_onnx or self.has_caffe

    def _get_onnx_net(self):
        if not self.has_onnx:
            return None
        net = getattr(self._tls, "onnx_net", None)
        if net is None:
            net = cv2.dnn.readNetFromONNX(self.onnx_path)
            self._tls.onnx_net = net
        return net

    def _get_caffe_net(self):
        if not self.has_caffe:
            return None
        net = getattr(self._tls, "caffe_net", None)
        if net is None:
            net = cv2.dnn.readNet(self.caffe_weights, self.caffe_model)
            self._tls.caffe_net = net
        return net

    def _warp_96(
        self,
        bgr: np.ndarray,
        face_box: Sequence[int],
        yunet_row: np.ndarray | None = None,
    ) -> np.ndarray:
        if yunet_row is not None and len(yunet_row) >= 14:
            src = np.asarray(yunet_row[4:14], dtype=np.float32).reshape(5, 2)
            mat, _ = cv2.estimateAffinePartial2D(src, ARC_96_REF, method=cv2.LMEDS)
            if mat is not None:
                return cv2.warpAffine(bgr, mat, (96, 96), borderValue=0.0)

        top, right, bottom, left = (int(v) for v in face_box)
        bw, bh = max(1, right - left), max(1, bottom - top)
        cx, cy = (left + right) / 2.0, (top + bottom) / 2.0
        scale = 96.0 / (max(bw, bh) * 1.5)
        mat = np.array(
            [[scale, 0.0, 48.0 - cx * scale], [0.0, scale, 48.0 - cy * scale]],
            dtype=np.float32,
        )
        return cv2.warpAffine(bgr, mat, (96, 96), borderValue=0.0)

    def predict_male_prob(
        self,
        image_rgb: np.ndarray,
        face_box: Sequence[int],
        yunet_row: np.ndarray | None = None,
        flip_tta: bool = True,
    ) -> float | None:
        """Returns probability of Male in [0, 1], or None if no model is available."""
        onnx_net = self._get_onnx_net()
        if onnx_net is not None:
            try:
                bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
                crop = self._warp_96(bgr, face_box, yunet_row)
                rgb_chip = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32)
                onnx_net.setInput(rgb_chip)
                logits = onnx_net.forward()[0][:2]
                e1 = np.exp(logits - np.max(logits))
                p1 = float((e1 / np.sum(e1))[1])
                if not flip_tta:
                    return p1

                crop_f = cv2.flip(crop, 1)
                rgb_f = cv2.cvtColor(crop_f, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32)
                onnx_net.setInput(rgb_f)
                logits_f = onnx_net.forward()[0][:2]
                e2 = np.exp(logits_f - np.max(logits_f))
                p2 = float((e2 / np.sum(e2))[1])
                return 0.5 * (p1 + p2)
            except Exception as exc:
                logger.warning("ONNX gender inference failed: %s", exc)

        caffe_net = self._get_caffe_net()
        if caffe_net is not None:
            try:
                h, w = image_rgb.shape[:2]
                top, right, bottom, left = (int(v) for v in face_box)
                bw, bh = max(1, right - left), max(1, bottom - top)
                pad_x, pad_y = int(bw * 0.30), int(bh * 0.30)
                t = max(0, top - pad_y)
                b = min(h, bottom + pad_y)
                l = max(0, left - pad_x)
                r = min(w, right + pad_x)
                if b <= t or r <= l:
                    return None
                crop = cv2.cvtColor(image_rgb[t:b, l:r], cv2.COLOR_RGB2BGR)
                blob = cv2.dnn.blobFromImage(crop, 1.0, (227, 227), GENDER_MEAN_VALUES, swapRB=False)
                caffe_net.setInput(blob)
                p1 = float(caffe_net.forward()[0][0])
                if not flip_tta:
                    return p1
                blob_f = cv2.dnn.blobFromImage(
                    cv2.flip(crop, 1), 1.0, (227, 227), GENDER_MEAN_VALUES, swapRB=False
                )
                caffe_net.setInput(blob_f)
                p2 = float(caffe_net.forward()[0][0])
                return 0.5 * (p1 + p2)
            except Exception as exc:
                logger.warning("Caffe gender inference failed: %s", exc)

        return None

    def classify_with_embedding(
        self,
        image_rgb: np.ndarray,
        face_box: Sequence[int],
        yunet_row: np.ndarray | None = None,
        query_vec: np.ndarray | None = None,
        gender_weights: np.ndarray | None = None,
        gender_bias: float = 0.0,
        flip_tta: bool = True,
    ) -> tuple[str, float | None]:
        """Combines visual ONNX prediction with embedding-space gender logistic probe."""
        p_vis = self.predict_male_prob(
            image_rgb, face_box, yunet_row=yunet_row, flip_tta=flip_tta
        )

        p_emb = None
        if query_vec is not None and gender_weights is not None:
            logit = float(np.dot(query_vec, gender_weights) + gender_bias)
            logit = max(-20.0, min(20.0, logit))
            p_emb = 1.0 / (1.0 + float(np.exp(-logit)))

        if p_vis is not None and p_emb is not None:
            p_final = 0.65 * p_vis + 0.35 * p_emb
        elif p_vis is not None:
            p_final = p_vis
        elif p_emb is not None:
            p_final = p_emb
        else:
            return "Unknown", None

        if p_final >= 0.54:
            return "Male", p_final
        if p_final <= 0.46:
            return "Female", p_final
        return "Unknown", p_final


def fit_embedding_gender_probe(
    fused_matrix: np.ndarray,
    vis_male_probs: np.ndarray,
) -> tuple[np.ndarray, float] | tuple[None, float]:
    """
    Fits a balanced logistic classifier in the 256-D Dual-Engine space
    from high-confidence visual anchors (`>=0.97` vs `<=0.03`), returning
    calibrated `(weights, bias)` where `sigmoid(x @ weights + bias)` gives P(Male).
    """
    mask_m = vis_male_probs >= 0.97
    mask_f = vis_male_probs <= 0.03
    if int(mask_m.sum()) < 10 or int(mask_f.sum()) < 10:
        return None, 0.0

    X = np.vstack([fused_matrix[mask_m], fused_matrix[mask_f]]).astype(np.float64)
    y = np.concatenate(
        [np.ones(int(mask_m.sum())), np.zeros(int(mask_f.sum()))]
    ).astype(np.float64)

    # Sample weights for class balance
    n_m = float(mask_m.sum())
    n_f = float(mask_f.sum())
    sw = np.concatenate(
        [np.full(int(n_m), (n_m + n_f) / (2.0 * n_m)), np.full(int(n_f), (n_m + n_f) / (2.0 * n_f))]
    )

    dim = X.shape[1]
    w = np.zeros(dim, dtype=np.float64)
    b = 0.0
    reg = 2.0 / len(y)
    lr = 1.2

    for _ in range(250):
        logits = np.clip(X @ w + b, -20.0, 20.0)
        preds = 1.0 / (1.0 + np.exp(-logits))
        err = (preds - y) * sw
        grad_w = (X.T @ err) / len(y) + reg * w
        grad_b = float(np.mean(err))
        w -= lr * grad_w
        b -= lr * grad_b

    return w.astype(np.float32), float(b)


def load_gender_net(
    weights_path: str = GENDER_WEIGHTS_PATH,
    model_path: str = GENDER_MODEL_PATH,
):
    """Backwards-compatible factory returning a GenderClassifier instance."""
    clf = GenderClassifier(caffe_weights=weights_path, caffe_model=model_path)
    return clf if clf.is_loaded else None


def detect_gender(
    gender_net,
    image_rgb: np.ndarray,
    face_location: Sequence[int],
    net_lock: threading.Lock | None = None,
    yunet_row: np.ndarray | None = None,
) -> str:
    """Compatibility helper predicting 'Male', 'Female', or 'Unknown'."""
    if gender_net is None:
        return "Unknown"

    if isinstance(gender_net, GenderClassifier):
        p = gender_net.predict_male_prob(
            image_rgb, face_location, yunet_row=yunet_row, flip_tta=True
        )
        if p is None:
            return "Unknown"
        if p >= 0.54:
            return "Male"
        if p <= 0.46:
            return "Female"
        return "Unknown"

    try:
        height, width = image_rgb.shape[:2]
        top, right, bottom, left = (int(v) for v in face_location)
        top = max(0, min(top, height))
        bottom = max(0, min(bottom, height))
        left = max(0, min(left, width))
        right = max(0, min(right, width))
        if bottom <= top or right <= left:
            return "Unknown"

        face_bgr = cv2.cvtColor(image_rgb[top:bottom, left:right], cv2.COLOR_RGB2BGR)
        blob = cv2.dnn.blobFromImage(face_bgr, 1.0, (227, 227), GENDER_MEAN_VALUES, swapRB=False)
        if net_lock is not None:
            with net_lock:
                gender_net.setInput(blob)
                preds = gender_net.forward()
        else:
            gender_net.setInput(blob)
            preds = gender_net.forward()
        return GENDER_LIST[int(np.argmax(preds[0]))]
    except Exception as exc:
        logger.warning("Gender detection failed: %s", exc)
        return "Unknown"


class FacePipeline:
    """
    Thread-safe Dual-Engine Fusion detector & feature extractor:
    - Detection: YuNet ONNX (with adaptive threshold + rotation fallback + dlib HOG fallback)
    - Embeddings: SFace ONNX (5-pt aligned 128-D) + dlib ResNet-29 (128-D)
    - Query TTA: horizontal-flip averaging
    """

    def __init__(
        self,
        yunet_path: str = YUNET_MODEL_PATH,
        sface_path: str = SFACE_MODEL_PATH,
        score_threshold: float = 0.60,
        nms_threshold: float = 0.30,
    ) -> None:
        self.yunet_path = yunet_path
        self.sface_path = sface_path
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.has_yunet = os.path.exists(yunet_path)
        self.has_sface = os.path.exists(sface_path)
        self._tls = threading.local()
        self._yunet_lock = threading.Lock()
        self._sface_lock = threading.Lock()
        self._yunet = None
        self._sface = None

    def _get_yunet(self, score_thresh: float | None = None):
        if not self.has_yunet:
            return None
        if self._yunet is None:
            self._yunet = cv2.FaceDetectorYN.create(
                self.yunet_path,
                "",
                (320, 320),
                self.score_threshold,
                self.nms_threshold,
                5000,
            )
        if score_thresh is not None:
            self._yunet.setScoreThreshold(score_thresh)
        else:
            self._yunet.setScoreThreshold(self.score_threshold)
        return self._yunet

    def _get_sface(self):
        if not self.has_sface:
            return None
        if self._sface is None:
            self._sface = cv2.FaceRecognizerSF.create(self.sface_path, "")
        return self._sface

    def _detect_single_orientation(
        self,
        image_rgb: np.ndarray,
        min_box_size: int = 24,
        allow_hog_fallback: bool = True,
        score_thresh: float | None = None,
    ) -> tuple[tuple[int, int, int, int], np.ndarray | None, float] | None:
        height, width = image_rgb.shape[:2]
        if self.has_yunet:
            bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
            with self._yunet_lock:
                yunet = self._get_yunet(score_thresh=score_thresh)
                yunet.setInputSize((width, height))
                _, faces = yunet.detect(bgr)
            if faces is not None and len(faces) > 0:
                valid = [
                    row
                    for row in faces
                    if row[2] >= min_box_size and row[3] >= min_box_size
                ]
                if valid:
                    best = max(valid, key=lambda r: float(r[2] * r[3]) * float(r[14]))
                    x, y, bw, bh = (int(round(v)) for v in best[:4])
                    top = max(0, y)
                    left = max(0, x)
                    bottom = min(height, y + bh)
                    right = min(width, x + bw)
                    if bottom > top and right > left:
                        primary_area = bw * bh
                        self._tls.multiple_faces = any(
                            row is not best
                            and row[14] >= 0.75
                            and row[2] * row[3] >= primary_area * 0.35
                            for row in valid
                        )
                        quality = float(
                            np.sqrt(max(1, (bottom - top) * (right - left))) * float(best[14])
                        )
                        return (top, right, bottom, left), best, quality

        if not allow_hog_fallback:
            return None

        hog_faces = face_recognition.face_locations(image_rgb, number_of_times_to_upsample=1)
        if not hog_faces:
            return None
        best_hog = max(
            hog_faces,
            key=lambda b: max(0, b[2] - b[0]) * max(0, b[1] - b[3]),
        )
        top, right, bottom, left = best_hog
        if min(bottom - top, right - left) < min_box_size:
            return None
        quality = float(np.sqrt(max(1, (bottom - top) * (right - left))) * 0.75)
        return best_hog, None, quality

    def detect_primary_face(
        self,
        image_rgb: np.ndarray,
        min_box_size: int = 24,
        allow_hog_fallback: bool = True,
        allow_deep_retry: bool = False,
    ) -> tuple[tuple[int, int, int, int], np.ndarray | None, float] | None:
        """Detects the primary face in `image_rgb`, trying adaptive thresholds & rescue fallbacks if needed."""
        self._tls.multiple_faces = False
        res = self._detect_single_orientation(
            image_rgb,
            min_box_size=min_box_size,
            allow_hog_fallback=False,
            score_thresh=self.score_threshold,
        )
        if res is not None:
            return res
        res = self._detect_single_orientation(
            image_rgb,
            min_box_size=min_box_size,
            allow_hog_fallback=allow_hog_fallback and not allow_deep_retry,
            score_thresh=0.45,
        )
        if res is not None or not allow_deep_retry:
            return res

        # Deep rescue passes for ultra-tight, dark, or tiny real-world selfies
        res = self._detect_single_orientation(
            image_rgb,
            min_box_size=max(16, min(min_box_size, 18)),
            allow_hog_fallback=False,
            score_thresh=0.28,
        )
        if res is not None:
            return res

        if allow_hog_fallback:
            hog_faces = face_recognition.face_locations(image_rgb, number_of_times_to_upsample=2)
            if hog_faces:
                best_hog = max(hog_faces, key=lambda b: max(0, b[2] - b[0]) * max(0, b[1] - b[3]))
                t, r, b, l = best_hog
                if min(b - t, r - l) >= 16:
                    q = float(np.sqrt(max(1, (b - t) * (r - l))) * 0.72)
                    return best_hog, None, q
        return None

    def _detect_with_border_padding(
        self,
        image_rgb: np.ndarray,
        min_box_size: int = 18,
    ) -> tuple[tuple[int, int, int, int], np.ndarray | None, float] | None:
        """Adds border padding so edge-clipped close-up selfies can still be detected cleanly."""
        h, w = image_rgb.shape[:2]
        pad_y, pad_x = max(24, int(h * 0.24)), max(24, int(w * 0.24))
        padded = cv2.copyMakeBorder(
            image_rgb, pad_y, pad_y, pad_x, pad_x, borderType=cv2.BORDER_REPLICATE
        )
        det = self.detect_primary_face(
            padded, min_box_size=min_box_size, allow_hog_fallback=True, allow_deep_retry=True
        )
        if det is None:
            return None
        (pt, pr, pb, pl), yrow, qual = det
        top = max(0, min(h - 1, pt - pad_y))
        bottom = max(top + 1, min(h, pb - pad_y))
        left = max(0, min(w - 1, pl - pad_x))
        right = max(left + 1, min(w, pr - pad_x))
        if bottom - top < 12 or right - left < 12:
            return None
        mapped_row = None
        if yrow is not None and len(yrow) >= 15:
            mapped_row = np.asarray(yrow, dtype=np.float32).copy()
            mapped_row[0] -= pad_x
            mapped_row[1] -= pad_y
            for k in range(4, 14, 2):
                mapped_row[k] -= pad_x
                mapped_row[k + 1] -= pad_y
        return (top, right, bottom, left), mapped_row, qual

    @staticmethod
    def _enhance_full_rgb(image_rgb: np.ndarray) -> np.ndarray:
        """Applies full-frame LAB CLAHE contrast recovery before detection on dark/backlit photos."""
        lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(6, 6))
        l_eq = clahe.apply(l_chan)
        return np.ascontiguousarray(
            cv2.cvtColor(cv2.merge((l_eq, a_chan, b_chan)), cv2.COLOR_LAB2RGB),
            dtype=np.uint8,
        )

    @staticmethod
    def _align_roll_rgb(
        image_rgb: np.ndarray, yunet_row: np.ndarray | None
    ) -> tuple[np.ndarray, float] | None:
        """Levels noticeable head tilt (10°..45°) around eye midpoint so dlib sees an upright face."""
        if yunet_row is None or len(yunet_row) < 14:
            return None
        rx, ry = float(yunet_row[4]), float(yunet_row[5])
        lx, ly = float(yunet_row[6]), float(yunet_row[7])
        dx, dy = lx - rx, ly - ry
        if abs(dx) < 6.0:
            return None
        angle = float(np.degrees(np.arctan2(dy, dx)))
        if abs(angle) < 10.0 or abs(angle) > 45.0:
            return None
        h, w = image_rgb.shape[:2]
        center = ((rx + lx) * 0.5, (ry + ly) * 0.5)
        mat = cv2.getRotationMatrix2D(center, angle, 1.0)
        aligned = cv2.warpAffine(
            image_rgb, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        return np.ascontiguousarray(aligned, dtype=np.uint8), angle

    @staticmethod
    def _det_conf(det: tuple[tuple[int, int, int, int], np.ndarray | None, float] | None) -> float:
        if det is None:
            return 0.0
        if det[1] is not None and len(det[1]) >= 15:
            return float(det[1][14])
        return 0.35

    def get_last_diagnostics(self) -> dict[str, object]:
        """Returns thread-local extraction telemetry from the latest `extract_features` call."""
        diag = getattr(self._tls, "last_diag", None)
        return dict(diag) if isinstance(diag, dict) else {}

    def _extract_single(
        self,
        image_rgb: np.ndarray,
        face_box: tuple[int, int, int, int],
        yunet_row: np.ndarray | None,
        compute_dlib: bool = True,
        num_jitters: int = 1,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        dlib_vec = None
        if compute_dlib:
            dlib_res = face_recognition.face_encodings(
                image_rgb, [face_box], num_jitters=num_jitters
            )
            if dlib_res:
                dl = np.asarray(dlib_res[0], dtype=np.float32)
                dlib_vec = _l2_normalize(dl)

        sface_vec = None
        if self.has_sface:
            bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
            with self._sface_lock:
                sface = self._get_sface()
                if yunet_row is not None:
                    aligned = sface.alignCrop(bgr, yunet_row)
                else:
                    top, right, bottom, left = face_box
                    aligned = cv2.resize(bgr[top:bottom, left:right], (112, 112))
                feat = sface.feature(aligned).flatten().astype(np.float32)
            sface_vec = _l2_normalize(feat)

        return dlib_vec, sface_vec

    @staticmethod
    def _enhance_low_light_rgb(
        image_rgb: np.ndarray, face_box: tuple[int, int, int, int]
    ) -> np.ndarray | None:
        """Applies gentle LAB CLAHE only when the face crop is dark or low-contrast."""
        top, right, bottom, left = face_box
        crop = image_rgb[top:bottom, left:right]
        if crop.size == 0:
            return None
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        if float(gray.mean()) >= 85.0 and float(gray.std()) >= 34.0:
            return None
        lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        l_eq = clahe.apply(l_chan)
        return np.ascontiguousarray(
            cv2.cvtColor(cv2.merge((l_eq, a_chan, b_chan)), cv2.COLOR_LAB2RGB),
            dtype=np.uint8,
        )

    def extract_features(
        self,
        image_rgb: np.ndarray,
        use_flip_tta: bool = True,
        min_box_size: int = 24,
        compute_dlib: bool = True,
        allow_hog_fallback: bool = True,
        try_rotations: bool = False,
        num_jitters: int = 1,
        enhance_lighting: bool = False,
    ) -> (
        tuple[
            np.ndarray | None,
            np.ndarray | None,
            tuple[int, int, int, int],
            float,
            np.ndarray | None,
            np.ndarray,
        ]
        | None
    ):
        """
        Extracts (dlib_128, sface_128, face_box, quality, yunet_row, oriented_rgb).
        If `try_rotations=True`, rescues rotated (90°/180°/270°), dark (pre-detection CLAHE),
        and edge-clipped (border-padded) selfies reliably.
        """
        diag: dict[str, object] = {
            "rotated_deg": 0,
            "lighting_boosted": False,
            "border_padded": False,
            "roll_leveled": False,
            "flip_tta": False,
            "single_branch": False,
            "multiple_faces": False,
        }
        working_rgb = image_rgb
        detected = self.detect_primary_face(
            working_rgb,
            min_box_size=min_box_size,
            allow_hog_fallback=allow_hog_fallback and not try_rotations,
            allow_deep_retry=False,
        )
        base_conf = self._det_conf(detected)
        diag["multiple_faces"] = getattr(self._tls, "multiple_faces", False)

        # Rescue 1: dark/backlit upright frame via full-frame LAB CLAHE before detection
        if (detected is None or base_conf < 0.70) and enhance_lighting:
            lit_full = self._enhance_full_rgb(image_rgb)
            det_lit_up = self.detect_primary_face(
                lit_full,
                min_box_size=min_box_size,
                allow_hog_fallback=allow_hog_fallback and not try_rotations,
                allow_deep_retry=False,
            )
            lit_conf = self._det_conf(det_lit_up)
            if det_lit_up is not None and (detected is None or lit_conf >= base_conf + 0.08):
                detected = det_lit_up
                working_rgb = lit_full
                base_conf = lit_conf
                diag["lighting_boosted"] = True
                diag["multiple_faces"] = self._tls.multiple_faces

        # Rescue 2: when upright confidence < 0.90, check 90°/270°/180° (~6ms total)
        # so sideways or upside-down selfies flip to the highest-confidence upright pose.
        if try_rotations and (detected is None or base_conf < 0.90):
            best_rot: tuple[
                tuple[tuple[int, int, int, int], np.ndarray | None, float],
                np.ndarray,
                int,
                bool,
                float,
                bool,
            ] | None = None
            for rot_code, deg in (
                (cv2.ROTATE_90_CLOCKWISE, 90),
                (cv2.ROTATE_90_COUNTERCLOCKWISE, 270),
                (cv2.ROTATE_180, 180),
            ):
                cand_rgb = np.ascontiguousarray(cv2.rotate(image_rgb, rot_code))
                cand_lit_used = False
                cand_det = self.detect_primary_face(
                    cand_rgb,
                    min_box_size=min_box_size,
                    allow_hog_fallback=False,
                    allow_deep_retry=False,
                )
                if cand_det is None and enhance_lighting:
                    cand_lit = self._enhance_full_rgb(cand_rgb)
                    cand_det = self.detect_primary_face(
                        cand_lit,
                        min_box_size=min_box_size,
                        allow_hog_fallback=False,
                        allow_deep_retry=False,
                    )
                    if cand_det is not None:
                        cand_rgb = cand_lit
                        cand_lit_used = True
                c_conf = self._det_conf(cand_det)
                if cand_det is not None and (best_rot is None or c_conf > best_rot[4]):
                    best_rot = (cand_det, cand_rgb, deg, cand_lit_used, c_conf, self._tls.multiple_faces)

            if best_rot is not None and (detected is None or best_rot[4] >= base_conf + 0.05):
                detected, working_rgb, rdeg, rlit, _, multiple_faces = best_rot
                diag["rotated_deg"] = rdeg
                diag["multiple_faces"] = multiple_faces
                if rlit:
                    diag["lighting_boosted"] = True

        # Rescue 3: deep retry on upright (relaxed YuNet 0.28 + HOG upsample=2)
        if detected is None and try_rotations:
            detected = self.detect_primary_face(
                working_rgb,
                min_box_size=min_box_size,
                allow_hog_fallback=allow_hog_fallback,
                allow_deep_retry=True,
            )
            diag["multiple_faces"] = self._tls.multiple_faces

        # Rescue 4: border padding for tight selfies cropped near chin/forehead edges
        if detected is None and try_rotations:
            padded_src = self._enhance_full_rgb(image_rgb) if enhance_lighting else image_rgb
            detected = self._detect_with_border_padding(padded_src, min_box_size=max(16, min(min_box_size, 18)))
            if detected is not None:
                working_rgb = padded_src
                diag["border_padded"] = True
                diag["multiple_faces"] = self._tls.multiple_faces
                if enhance_lighting:
                    diag["lighting_boosted"] = True

        if detected is None:
            self._tls.last_diag = diag
            return None

        face_box, yunet_row, quality = detected
        dl_accum, sf_accum = self._extract_single(
            working_rgb,
            face_box,
            yunet_row,
            compute_dlib=compute_dlib,
            num_jitters=num_jitters,
        )

        # Roll alignment when head is noticeably tilted (helps dlib ResNet box alignment)
        if try_rotations and yunet_row is not None:
            rolled = self._align_roll_rgb(working_rgb, yunet_row)
            if rolled is not None:
                roll_rgb, _angle = rolled
                det_roll = self.detect_primary_face(
                    roll_rgb, min_box_size=max(16, min_box_size), allow_hog_fallback=False
                )
                if det_roll is not None:
                    r_box, r_row, _ = det_roll
                    dl_r, sf_r = self._extract_single(
                        roll_rgb, r_box, r_row, compute_dlib=compute_dlib, num_jitters=1
                    )
                    if dl_r is not None:
                        dl_accum = dl_r if dl_accum is None else _l2_normalize(0.8 * dl_accum + 1.2 * dl_r)
                    if sf_r is not None:
                        sf_accum = sf_r if sf_accum is None else _l2_normalize(0.8 * sf_accum + 1.2 * sf_r)
                    diag["roll_leveled"] = True

        if enhance_lighting and not diag["lighting_boosted"]:
            lit_rgb = self._enhance_low_light_rgb(working_rgb, face_box)
            if lit_rgb is not None:
                diag["lighting_boosted"] = True
                det_lit = self.detect_primary_face(
                    lit_rgb, min_box_size=min_box_size, allow_hog_fallback=False
                )
                l_box, l_row = (det_lit[0], det_lit[1]) if det_lit else (face_box, yunet_row)
                dl_lit, sf_lit = self._extract_single(
                    lit_rgb, l_box, l_row, compute_dlib=compute_dlib, num_jitters=1
                )
                if dl_lit is not None:
                    dl_accum = dl_lit if dl_accum is None else _l2_normalize(dl_accum + 0.65 * dl_lit)
                if sf_lit is not None:
                    sf_accum = sf_lit if sf_accum is None else _l2_normalize(sf_accum + 0.65 * sf_lit)

        if dl_accum is None and sf_accum is None:
            self._tls.last_diag = diag
            return None

        if use_flip_tta:
            flipped_rgb = np.ascontiguousarray(working_rgb[:, ::-1, :])
            det_flip = self.detect_primary_face(
                flipped_rgb, min_box_size=min_box_size, allow_hog_fallback=False
            )
            if det_flip is not None:
                f_box, f_row, _ = det_flip
                dl2, sf2 = self._extract_single(
                    flipped_rgb, f_box, f_row, compute_dlib=compute_dlib, num_jitters=1
                )
                if dl2 is not None:
                    dl_accum = dl2 if dl_accum is None else _l2_normalize(dl_accum + dl2)
                if sf2 is not None:
                    sf_accum = sf2 if sf_accum is None else _l2_normalize(sf_accum + sf2)
                if dl2 is not None or sf2 is not None:
                    diag["flip_tta"] = True

        diag["single_branch"] = (dl_accum is None) != (sf_accum is None)
        self._tls.last_diag = diag
        return dl_accum, sf_accum, face_box, quality, yunet_row, working_rgb


def fuse_embeddings(
    dlib_vecs: np.ndarray,
    sface_vecs: np.ndarray | None = None,
    mu_dlib: np.ndarray | None = None,
    mu_sface: np.ndarray | None = None,
    w_dlib: float = DEFAULT_W_DLIB,
    w_sface: float = DEFAULT_W_SFACE,
) -> np.ndarray:
    """Mean-centers and L2-normalizes each branch, then concatenates into unit vectors."""
    dl = np.asarray(dlib_vecs, dtype=np.float32)
    if mu_dlib is not None:
        dl = dl - np.asarray(mu_dlib, dtype=np.float32)
    dl = _l2_normalize(dl)

    if sface_vecs is None or sface_vecs.size == 0:
        return dl

    sf = np.asarray(sface_vecs, dtype=np.float32)
    if mu_sface is not None:
        sf = sf - np.asarray(mu_sface, dtype=np.float32)
    sf = _l2_normalize(sf)

    fused = np.concatenate([w_dlib * dl, w_sface * sf], axis=-1)
    return _l2_normalize(fused).astype(np.float32)


def deduplicate_vectors(
    filenames: Sequence[str],
    fused_matrix: np.ndarray,
    quality_scores: Sequence[float] | None = None,
    similarity_threshold: float = 0.90,
    person_keys: Sequence[str] | None = None,
) -> list[int]:
    """Greedy near-duplicate clustering keeping highest-quality representative per cluster."""
    n = len(filenames)
    if n == 0:
        return []
    scores = (
        np.asarray(quality_scores, dtype=np.float32)
        if quality_scores is not None
        else np.ones(n, dtype=np.float32)
    )
    order = np.argsort(-scores, kind="stable")
    vectors = np.ascontiguousarray(fused_matrix[order], dtype=np.float32)
    names = np.asarray(person_keys)[order] if person_keys is not None else None
    kept = np.zeros(n, dtype=bool)
    for start in range(0, n, 192):
        stop = min(n, start + 192)
        similar = vectors[start:stop] @ vectors[:stop].T
        duplicate = similar >= similarity_threshold
        if names is not None:
            different = (names[start:stop, None] != names[None, :stop]) & (
                (names[start:stop, None] != "") & (names[None, :stop] != "")
            )
            duplicate &= ~different | (similar >= max(0.985, similarity_threshold))
        for row in range(start, stop):
            kept[row] = not np.any(duplicate[row - start, :row] & kept[:row])
    return sorted(order[kept].tolist())


def person_key(name: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", name).casefold() if c.isalnum())


class FaceIndex:
    """
    Scalable Dual-Engine face index supporting:
    - Exact BLAS SGEMV cosine search + optional HNSW ANN (`>25k` faces)
    - Gender-neutralized cross-gender structural similarity (`v - proj(gender_dir)`)
    - Strict consensus-filtered gender pools & query-time result diversity
    """

    def __init__(
        self,
        filenames: Sequence[str],
        fused_encodings: np.ndarray,
        genders: Sequence[str] | None = None,
        quality_scores: Sequence[float] | None = None,
        mu_dlib: np.ndarray | None = None,
        mu_sface: np.ndarray | None = None,
        w_dlib: float = DEFAULT_W_DLIB,
        w_sface: float = DEFAULT_W_SFACE,
        gender_weights: np.ndarray | None = None,
        gender_bias: float = 0.0,
        engine_mode: str = "dual",
        hnsw_index=None,
        display_names: Sequence[str] | None = None,
        sources: Sequence[str] | None = None,
    ) -> None:
        if len(filenames) != len(fused_encodings):
            raise ValueError("filenames and fused_encodings length mismatch")

        self.filenames: tuple[str, ...] = tuple(filenames)
        self.filename_set: frozenset[str] = frozenset(self.filenames)
        self.filename_to_idx: dict[str, int] = {f: i for i, f in enumerate(self.filenames)}
        self.display_names: tuple[str, ...] = (
            tuple(str(n) for n in display_names)
            if display_names is not None
            else ("",) * len(self.filenames)
        )
        self.person_keys = tuple(
            person_key(name) for name in self.display_names
        )
        self.named_person_count = len({key for key in self.person_keys if key})
        self.remote_count = sum(name.startswith(("http://", "https://")) for name in self.filenames)
        self.sources: tuple[str, ...] = (
            tuple(str(s) for s in sources)
            if sources is not None
            else ("",) * len(self.filenames)
        )
        self.encodings: np.ndarray = (
            np.ascontiguousarray(fused_encodings, dtype=np.float32)
            if len(self.filenames) > 0
            else np.empty((0, 256 if engine_mode == "dual" else 128), dtype=np.float32)
        )
        self.genders: list[str] = (
            list(genders) if genders is not None else [""] * len(self.filenames)
        )
        self.quality_scores: np.ndarray = (
            np.asarray(quality_scores, dtype=np.float32)
            if quality_scores is not None
            else np.full(len(self.filenames), 60.0, dtype=np.float32)
        )
        self._quality_bonus = 0.012 * np.clip(self.quality_scores / 220.0, 0.0, 1.0)
        self.mu_dlib = mu_dlib
        self.mu_sface = mu_sface
        self.w_dlib = float(w_dlib)
        self.w_sface = float(w_sface)
        self.gender_weights = gender_weights
        self.gender_bias = float(gender_bias)
        self.engine_mode = engine_mode
        self.hnsw_index = hnsw_index
        self._lock = threading.Lock()

        # Precompute gender-neutralized embeddings for structural cross-gender matching
        if gender_weights is not None and len(self.encodings) > 0:
            g_unit = _l2_normalize(np.asarray(gender_weights, dtype=np.float32))
            self._gender_unit: np.ndarray | None = g_unit
            proj = (self.encodings @ g_unit)[:, None] * g_unit[None, :]
            self.neutral_encodings: np.ndarray = np.ascontiguousarray(
                _l2_normalize(self.encodings - proj), dtype=np.float32
            )
        else:
            self._gender_unit = None
            self.neutral_encodings = self.encodings

    def __len__(self) -> int:
        return len(self.filenames)

    @property
    def cached_gender_count(self) -> int:
        return sum(1 for g in self.genders if g in GENDER_LIST)

    @property
    def ann_enabled(self) -> bool:
        return self.hnsw_index is not None

    def get_metadata(self, filename: str) -> tuple[int | None, str, str]:
        """Returns `(index, display_name, source)` for an indexed entry."""
        idx = self.filename_to_idx.get(filename)
        if idx is None:
            return None, "", ""
        name = self.display_names[idx] if idx < len(self.display_names) else ""
        src = self.sources[idx] if idx < len(self.sources) else ""
        return idx, name, src

    def encode_query(
        self,
        dlib_vec: np.ndarray | None,
        sface_vec: np.ndarray | None,
    ) -> np.ndarray | None:
        if self.engine_mode == "dual":
            if dlib_vec is not None and sface_vec is not None:
                return fuse_embeddings(
                    dlib_vec,
                    sface_vec,
                    mu_dlib=self.mu_dlib,
                    mu_sface=self.mu_sface,
                    w_dlib=self.w_dlib,
                    w_sface=self.w_sface,
                )
            if dlib_vec is not None:
                dl = fuse_embeddings(dlib_vec, mu_dlib=self.mu_dlib)
                return np.concatenate([dl, np.zeros(128, dtype=np.float32)]).astype(np.float32)
            if sface_vec is not None:
                sf = fuse_embeddings(sface_vec, mu_dlib=self.mu_sface)
                return np.concatenate([np.zeros(128, dtype=np.float32), sf]).astype(np.float32)
            return None
        if self.engine_mode == "sface":
            if sface_vec is None:
                return None
            return fuse_embeddings(sface_vec, mu_dlib=self.mu_sface)
        if dlib_vec is None:
            return None
        if self.mu_dlib is not None:
            return fuse_embeddings(dlib_vec, mu_dlib=self.mu_dlib)
        return _l2_normalize(np.asarray(dlib_vec, dtype=np.float32))

    @classmethod
    def load(
        cls,
        index_path: str | os.PathLike[str] = INDEX_FILE,
        encodings_path: str | os.PathLike[str] = ENCODINGS_FILE,
        genders_path: str | os.PathLike[str] = GENDERS_FILE,
        hnsw_path: str | os.PathLike[str] = HNSW_FILE,
        db_folder: str | os.PathLike[str] | None = None,
        remote_only: bool = False,
    ) -> FaceIndex | None:
        if os.path.exists(index_path):
            return cls._load_npz(
                index_path,
                hnsw_path=hnsw_path,
                db_folder=db_folder,
                remote_only=remote_only,
            )
        if not remote_only and os.path.exists(encodings_path):
            return cls._load_legacy_npy(
                encodings_path, genders_path=genders_path, db_folder=db_folder
            )
        logger.warning("Neither '%s' nor '%s' found.", index_path, encodings_path)
        return None

    @classmethod
    def _load_npz(
        cls,
        index_path: str | os.PathLike[str],
        hnsw_path: str | os.PathLike[str] = HNSW_FILE,
        db_folder: str | os.PathLike[str] | None = None,
        remote_only: bool = False,
    ) -> FaceIndex:
        with np.load(index_path, allow_pickle=False) as raw:
            raw_files = [str(f) for f in raw["filenames"]]
            display_names = (
                [str(n) for n in raw["display_names"]]
                if "display_names" in raw
                else [""] * len(raw_files)
            )
            sources = (
                [str(s) for s in raw["sources"]]
                if "sources" in raw
                else [""] * len(raw_files)
            )
            dl_mat = np.asarray(raw["dlib_encodings"], dtype=np.float32)
            sf_mat = (
                np.asarray(raw["sface_encodings"], dtype=np.float32)
                if "sface_encodings" in raw and raw["sface_encodings"].size > 0
                else None
            )
            genders = (
                [str(g) for g in raw["genders"]]
                if "genders" in raw
                else [""] * len(raw_files)
            )
            qualities = (
                np.asarray(raw["quality_scores"], dtype=np.float32)
                if "quality_scores" in raw
                else np.full(len(raw_files), 60.0, dtype=np.float32)
            )
            w_dlib = float(raw["w_dlib"]) if "w_dlib" in raw else DEFAULT_W_DLIB
            w_sface = float(raw["w_sface"]) if "w_sface" in raw else DEFAULT_W_SFACE
            mu_dlib = (
                np.asarray(raw["mu_dlib"], dtype=np.float32)
                if "mu_dlib" in raw and raw["mu_dlib"].size > 0
                else None
            )
            mu_sface = (
                np.asarray(raw["mu_sface"], dtype=np.float32)
                if "mu_sface" in raw and raw["mu_sface"].size > 0
                else None
            )
            gender_weights = (
                np.asarray(raw["gender_weights"], dtype=np.float32)
                if "gender_weights" in raw and raw["gender_weights"].size > 0
                else None
            )
            gender_bias = float(raw["gender_bias"]) if "gender_bias" in raw else 0.0

        original_count = len(raw_files)
        if remote_only:
            keep = [i for i, fname in enumerate(raw_files) if fname.startswith(("http://", "https://"))]
        elif db_folder is not None:
            keep = [
                i
                for i, fname in enumerate(raw_files)
                if fname.startswith(("http://", "https://"))
                or os.path.isfile(os.path.join(db_folder, fname))
            ]
        else:
            keep = list(range(len(raw_files)))

        if len(keep) != len(raw_files):
            raw_files = [raw_files[i] for i in keep]
            display_names = [display_names[i] for i in keep]
            sources = [sources[i] for i in keep]
            dl_mat = dl_mat[keep]
            if sf_mat is not None:
                sf_mat = sf_mat[keep]
            genders = [genders[i] for i in keep]
            qualities = qualities[keep]

        if len(raw_files) == 0:
            return cls([], np.empty((0, 256), dtype=np.float32), engine_mode="dual")

        if mu_dlib is None and len(dl_mat) > 0:
            mu_dlib = dl_mat.mean(axis=0)
        if sf_mat is not None and mu_sface is None and len(sf_mat) > 0:
            mu_sface = sf_mat.mean(axis=0)

        engine_mode = "dual" if sf_mat is not None else "dlib_centered"
        fused = fuse_embeddings(
            dl_mat,
            sf_mat,
            mu_dlib=mu_dlib,
            mu_sface=mu_sface,
            w_dlib=w_dlib,
            w_sface=w_sface,
        )

        hnsw_idx = None
        if (
            hnswlib is not None
            and os.path.exists(hnsw_path)
            and len(keep) == original_count
            and len(raw_files) > ANN_THRESHOLD_COUNT
        ):
            try:
                p = hnswlib.Index(space="cosine", dim=fused.shape[1])
                p.load_index(str(hnsw_path), max_elements=len(raw_files))
                if p.get_current_count() == len(raw_files):
                    p.set_ef(128)
                    hnsw_idx = p
            except Exception as exc:
                logger.warning("Could not load HNSW index '%s': %s", hnsw_path, exc)

        idx = cls(
            filenames=raw_files,
            fused_encodings=fused,
            genders=genders,
            quality_scores=qualities,
            mu_dlib=mu_dlib,
            mu_sface=mu_sface,
            w_dlib=w_dlib,
            w_sface=w_sface,
            gender_weights=gender_weights,
            gender_bias=gender_bias,
            engine_mode=engine_mode,
            hnsw_index=hnsw_idx,
            display_names=display_names,
            sources=sources,
        )
        logger.info(
            "Loaded %s face index: %d embeddings (%d high-confidence genders, ann=%s).",
            engine_mode,
            len(idx),
            idx.cached_gender_count,
            idx.ann_enabled,
        )
        return idx

    @classmethod
    def _load_legacy_npy(
        cls,
        encodings_path: str | os.PathLike[str],
        genders_path: str | os.PathLike[str] = GENDERS_FILE,
        db_folder: str | os.PathLike[str] | None = None,
    ) -> FaceIndex:
        mapping = np.load(encodings_path, allow_pickle=True).item()
        if not isinstance(mapping, dict) or not mapping:
            return cls([], np.empty((0, 128), dtype=np.float32), engine_mode="dlib_legacy")

        filenames = []
        vecs = []
        for fname, vec in mapping.items():
            if db_folder is not None and not os.path.isfile(os.path.join(db_folder, str(fname))):
                continue
            arr = np.asarray(vec, dtype=np.float32)
            if arr.shape == (128,):
                filenames.append(str(fname))
                vecs.append(_l2_normalize(arr))

        mat = np.vstack(vecs) if vecs else np.empty((0, 128), dtype=np.float32)
        mu_dlib = mat.mean(axis=0) if len(mat) > 0 else None
        centered = fuse_embeddings(mat, mu_dlib=mu_dlib) if len(mat) > 0 else mat

        genders = [""] * len(filenames)
        if os.path.exists(genders_path):
            try:
                gender_map = np.load(genders_path, allow_pickle=True).item()
                if isinstance(gender_map, dict):
                    genders = [str(gender_map.get(f, "")) for f in filenames]
            except Exception as exc:
                logger.warning("Could not load gender cache '%s': %s", genders_path, exc)

        return cls(
            filenames=filenames,
            fused_encodings=centered,
            genders=genders,
            mu_dlib=mu_dlib,
            engine_mode="dlib_centered",
        )

    def _diverse_top_k(
        self,
        candidate_indices: Sequence[int] | np.ndarray,
        candidate_sims: Sequence[float] | np.ndarray,
        top_k: int,
        diversity_threshold: float = 0.85,
    ) -> list[tuple[float, str]]:
        selected: list[tuple[float, str]] = []
        selected_indices: list[int] = []
        seen_names: set[str] = set()

        for raw_idx, sim in zip(candidate_indices, candidate_sims):
            idx = int(raw_idx)
            name = self.person_keys[idx]
            if name and name in seen_names:
                continue
            # Different named people can genuinely look alike. Only suppress very
            # close duplicates across labels, while keeping legacy visual diversity.
            if any(
                float(self.encodings[idx] @ self.encodings[other])
                >= (max(diversity_threshold, 0.96) if name and self.person_keys[other] else diversity_threshold)
                for other in selected_indices
            ):
                continue
            selected.append((float(sim), self.filenames[idx]))
            selected_indices.append(idx)
            if name:
                seen_names.add(name)
            if len(selected) >= top_k:
                break
        return selected

    def _rank_candidates(
        self,
        indices: np.ndarray,
        similarities: np.ndarray,
        rank_scores: np.ndarray,
        top_k: int,
        diversity_threshold: float,
    ) -> list[tuple[float, str]]:
        if top_k < 1 or len(indices) == 0:
            return []
        pool_size = min(len(indices), max(64, top_k * 20))
        while True:
            if pool_size == len(indices):
                pool = np.arange(len(indices))
            else:
                pool = np.argpartition(-rank_scores, pool_size - 1)[:pool_size]
                threshold = rank_scores[pool].min()
                pool = np.flatnonzero(rank_scores >= threshold)
            order = pool[np.lexsort((indices[pool], -rank_scores[pool]))]
            ranked = self._diverse_top_k(
                indices[order], similarities[indices[order]], top_k, diversity_threshold
            )
            if len(ranked) == top_k or pool_size == len(indices):
                return ranked
            pool_size = min(len(indices), pool_size * 2)

    def _query_similarities(
        self,
        query_vec: np.ndarray,
        neutral: bool = False,
    ) -> tuple[np.ndarray, bool]:
        """Computes normalized cosine similarities supporting both full 256-D and single-branch fallback."""
        q = _l2_normalize(np.asarray(query_vec, dtype=np.float32))
        if self.engine_mode == "dual" and len(q) == 256 and self.encodings.shape[1] == 256:
            dl_norm = float(np.linalg.norm(q[:128]))
            sf_norm = float(np.linalg.norm(q[128:]))
            if sf_norm < 1e-6:
                mat = self.encodings[:, :128]
                sims = np.einsum("ij,j->i", mat, _l2_normalize(q[:128]))
                return sims / np.maximum(np.linalg.norm(mat, axis=1), 1e-9), True
            if dl_norm < 1e-6:
                mat = self.encodings[:, 128:]
                sims = np.einsum("ij,j->i", mat, _l2_normalize(q[128:]))
                return sims / np.maximum(np.linalg.norm(mat, axis=1), 1e-9), True

        if neutral and self._gender_unit is not None:
            q_neutral = _l2_normalize(q - float(np.dot(q, self._gender_unit)) * self._gender_unit)
            return np.einsum("ij,j->i", self.neutral_encodings, q_neutral), False
        return np.einsum("ij,j->i", self.encodings, q), False

    def best_matches(
        self,
        query_vec: np.ndarray,
        top_k: int = 3,
        diversity_threshold: float = 0.85,
        user_gender: str | None = None,
        similarities: np.ndarray | None = None,
    ) -> list[tuple[float, str]]:
        if top_k < 1 or len(self) == 0:
            return []

        indices = np.arange(len(self))
        if similarities is None:
            q = _l2_normalize(np.asarray(query_vec, dtype=np.float32))
            partial = self.engine_mode == "dual" and not (np.any(q[:128]) and np.any(q[128:]))
            if self.hnsw_index is not None and not partial:
                pool_size = min(len(self), max(128, top_k * 40))
                labels, distances = self.hnsw_index.knn_query(q.reshape(1, -1), k=pool_size)
                indices = labels[0].astype(np.int64)
                similarities = np.empty(len(self), dtype=np.float32)
                similarities[indices] = 1.0 - distances[0]
            else:
                similarities, _ = self._query_similarities(q)

        ranks = similarities[indices] + self._quality_bonus[indices]
        if user_gender in GENDER_LIST:
            affinity = np.fromiter(
                (0.025 if self.genders[i] == user_gender else 0.0 for i in indices),
                dtype=np.float32,
                count=len(indices),
            )
            ranks += affinity
        selected = self._rank_candidates(indices, similarities, ranks, top_k, diversity_threshold)
        if len(selected) < top_k and len(indices) < len(self):
            exact, _ = self._query_similarities(query_vec)
            return self.best_matches(query_vec, top_k, diversity_threshold, user_gender, exact)
        return selected

    def cross_gender_matches(
        self,
        query_vec: np.ndarray,
        user_gender: str,
        db_folder: str,
        gender_net,
        pipeline: FacePipeline | None = None,
        net_lock: threading.Lock | None = None,
        top_k: int = 3,
        diversity_threshold: float = 0.85,
        similarities: np.ndarray | None = None,
    ) -> list[tuple[float, str]]:
        if top_k < 1 or user_gender not in GENDER_LIST or len(self) == 0:
            return []

        want_gender = "Female" if user_gender == "Male" else "Male"
        if similarities is None:
            similarities, _ = self._query_similarities(query_vec, neutral=True)
        ranks = similarities + self._quality_bonus

        with self._lock:
            genders = list(self.genders)
        matched = [i for i, gender in enumerate(genders) if gender == want_gender]

        # Older local indexes may lack labels. Inspect only competitive local
        # portraits and keep all third-party downloads out of the request path.
        if gender_net is not None:
            uncached = [
                i for i, gender in enumerate(genders)
                if not gender and not self.filenames[i].startswith(("http://", "https://"))
            ]
            likely = sorted(uncached, key=ranks.__getitem__, reverse=True)[: max(8, top_k * 3)]
            for i in likely:
                try:
                    rgb = load_image_rgb(Path(db_folder) / self.filenames[i], max_dimension=560)
                    det = pipeline.detect_primary_face(rgb) if pipeline is not None else None
                    if det is None and pipeline is None:
                        boxes = face_recognition.face_locations(rgb)
                        det = (boxes[0], None, 0.0) if boxes else None
                    gender = (
                        detect_gender(gender_net, rgb, det[0], net_lock=net_lock, yunet_row=det[1])
                        if det is not None else "Unknown"
                    )
                except (OSError, ValueError, Image.DecompressionBombError):
                    gender = "Unknown"
                with self._lock:
                    self.genders[i] = gender
                if gender == want_gender:
                    matched.append(i)

        indices = np.asarray(matched, dtype=np.int64)
        return self._rank_candidates(indices, similarities, ranks[indices], top_k, diversity_threshold)

    def explain_match(
        self,
        filename: str,
        match_score: float,
        match_percent: int,
        rank: int,
        query_vec: np.ndarray,
        cross_gender: bool = False,
        all_sims: np.ndarray | None = None,
        user_profile: dict[str, tuple[float, ...]] | None = None,
        cand_profile: dict[str, tuple[float, ...]] | None = None,
        extract_diag: dict[str, object] | None = None,
        gender_uncertain: bool = False,
    ) -> dict[str, object]:
        """
        Builds a warm, easy-to-read explanation focused on visible physical and
        facial features (eyes, brows, bone structure, nose, lips & expression).
        """
        idx = self.filename_to_idx.get(filename)
        display_name = (
            self.display_names[idx]
            if idx is not None and idx < len(self.display_names) and self.display_names[idx]
            else "your matched celebrity"
        )

        # Estimate facial silhouette vs inner feature alignment using everyday physical concepts
        structural_pct: int | None = None
        feature_pct: int | None = None
        neutral_pct: int | None = None
        q = _l2_normalize(np.asarray(query_vec, dtype=np.float32))
        if idx is not None and self.engine_mode == "dual" and self.encodings.shape[1] == 256 and len(q) == 256:
            db_vec = self.encodings[idx]
            if float(np.linalg.norm(q[:128])) > 1e-6:
                dl_sim = float(np.dot(_l2_normalize(q[:128]), _l2_normalize(db_vec[:128])))
                structural_pct = cosine_to_percent(dl_sim, cross_gender=cross_gender)
            if float(np.linalg.norm(q[128:])) > 1e-6:
                sf_sim = float(np.dot(_l2_normalize(q[128:]), _l2_normalize(db_vec[128:])))
                feature_pct = cosine_to_percent(sf_sim, cross_gender=cross_gender)
            if self._gender_unit is not None:
                qn = _l2_normalize(q - float(np.dot(q, self._gender_unit)) * self._gender_unit)
                neutral_sim = float(np.dot(qn, self.neutral_encodings[idx]))
                neutral_pct = cosine_to_percent(neutral_sim, cross_gender=True)

        user_traits = describe_landmark_summary(user_profile) if user_profile else {}
        region_results = compare_landmark_profiles(user_profile, cand_profile)
        reasons: list[dict[str, str]] = []

        if region_results:
            for item in region_results[:4]:
                tone = "high" if item["pct"] >= 84 else "mid"
                detail_text = str(item["detail"])
                u_cue = user_traits.get(str(item["region"]))
                if u_cue:
                    detail_text = f"{u_cue} {detail_text}"
                reasons.append(
                    {
                        "trait": item["label"],
                        "score_label": f"{item['pct']}%",
                        "detail": detail_text,
                        "tone": tone,
                    }
                )
        else:
            bone_cue = user_traits.get("jaw_shape") or "Matched cheekbone balance, face width, and jawline contour."
            eye_cue = user_traits.get("eye_brow") or "Aligned eye openness, brow arch spacing, and upper-face framing."
            mid_cue = user_traits.get("nose_mid") or user_traits.get("mouth_lower") or "Consistent nose bridge, lip shape, and smile symmetry."

            if structural_pct is not None:
                reasons.append(
                    {
                        "trait": "Face Shape & Bone Structure",
                        "score_label": f"{structural_pct}%",
                        "detail": bone_cue,
                        "tone": "high" if structural_pct >= 84 else "mid",
                    }
                )
            if feature_pct is not None:
                reasons.append(
                    {
                        "trait": "Eyes, Brows & Expression",
                        "score_label": f"{feature_pct}%",
                        "detail": eye_cue,
                        "tone": "high" if feature_pct >= 84 else "mid",
                    }
                )
            reasons.append(
                {
                    "trait": "Nose, Lips & Mid-Face Balance",
                    "score_label": f"{(neutral_pct if cross_gender and neutral_pct is not None else match_percent)}%",
                    "detail": f"{mid_cue}{' Balanced across styles & expression.' if cross_gender else ''}".strip(),
                    "tone": "high" if match_percent >= 82 else "mid",
                }
            )

        # Human-friendly summary & subtle difference description
        if region_results:
            strongest = region_results[0]
            runner = region_results[1] if len(region_results) > 1 else None
            weakest = region_results[-1]
            second_clause = f" and {runner['label'].lower()} ({runner['pct']}%)" if runner else ""
            summary = (
                f"{display_name} looks closest around the {strongest['label'].lower()} ({strongest['pct']}%)"
                f"{second_clause}."
            )
            if weakest["pct"] < strongest["pct"] - 4:
                diff_note = (
                    f"The main visual difference is in your {weakest['label']} ({weakest['pct']}%), "
                    f"keeping overall resemblance at {match_percent}%."
                )
            else:
                diff_note = (
                    f"Eyes, cheekbones, nose, and jawline align evenly ({weakest['pct']}%–{strongest['pct']}%), "
                    f"creating a balanced {match_percent}% lookalike match."
                )
        else:
            trait_hint = (
                "Shared eye-line framing, nose bridge proportions, and cheekbone-to-jaw structure"
                if not user_traits
                else f"{user_traits.get('jaw_shape', 'Balanced facial contour')} {user_traits.get('eye_brow', '')}".strip()
            )
            summary = (
                f"{display_name} ranks #{rank} for your facial likeness ({match_percent}%). "
                f"{trait_hint}"
            )
            if structural_pct is not None and feature_pct is not None and abs(structural_pct - feature_pct) >= 6:
                diff_note = (
                    "Your bone structure and subtle eye-mouth expressions align at slightly different levels; "
                    "smiling or turning slightly can shift visual emphasis."
                )
            else:
                diff_note = (
                    "Facial spacing, cheek contour, and lighting create this visual likeness—a different angle or expression may highlight another lookalike."
                )

        diag = extract_diag or {}
        adaptations: list[str] = []
        if diag.get("lighting_boosted"):
            adaptations.append("low-light contrast boost")
        if diag.get("rotated_deg"):
            adaptations.append("upright orientation adjustment")
        if diag.get("border_padded"):
            adaptations.append("tight-crop border padding")
        if diag.get("roll_leveled"):
            adaptations.append("head-tilt leveling")
        if gender_uncertain:
            adaptations.append("broadened appearance search for cross-gender styling")

        photo_note = (
            "Framing adjustments applied for clarity: " + ", ".join(adaptations) + "."
            if adaptations
            else "Compared cleanly in your portrait's natural lighting and head angle."
        )

        return {
            "reason_summary": summary,
            "match_reasons": reasons,
            "difference_note": diff_note,
            "photo_note": photo_note,
        }


def _pt_dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return float(np.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1])))


def extract_landmark_profile(
    image_rgb: np.ndarray,
    face_box: tuple[int, int, int, int],
) -> dict[str, tuple[float, ...]] | None:
    """Extracts rotation- and scale-invariant geometric facial ratios from 68 landmarks."""
    try:
        lms = face_recognition.face_landmarks(image_rgb, [face_box])
    except Exception:
        return None
    if not lms:
        return None
    lm = lms[0]
    required = (
        "chin",
        "left_eyebrow",
        "right_eyebrow",
        "nose_bridge",
        "nose_tip",
        "left_eye",
        "right_eye",
        "top_lip",
        "bottom_lip",
    )
    if any(k not in lm for k in required):
        return None
    chin = lm["chin"]
    l_brow, r_brow = lm["left_eyebrow"], lm["right_eyebrow"]
    nose_b, nose_t = lm["nose_bridge"], lm["nose_tip"]
    l_eye, r_eye = lm["left_eye"], lm["right_eye"]
    t_lip, b_lip = lm["top_lip"], lm["bottom_lip"]
    if (
        len(chin) < 17
        or len(l_brow) < 5
        or len(r_brow) < 5
        or len(nose_b) < 4
        or len(nose_t) < 5
        or len(l_eye) < 6
        or len(r_eye) < 6
        or len(t_lip) < 7
        or len(b_lip) < 7
    ):
        return None

    l_eye_c = tuple(np.mean(l_eye, axis=0))
    r_eye_c = tuple(np.mean(r_eye, axis=0))
    brow_mid = (
        0.5 * (l_brow[2][0] + r_brow[2][0]),
        0.5 * (l_brow[2][1] + r_brow[2][1]),
    )

    jaw_width = max(1.0, _pt_dist(chin[0], chin[16]))
    lower_jaw = max(1.0, _pt_dist(chin[4], chin[12]))
    eye_span = max(1.0, _pt_dist(l_eye_c, r_eye_c))
    face_height = max(1.0, _pt_dist(brow_mid, chin[8]))
    nose_len = max(1.0, _pt_dist(nose_b[0], nose_t[2]))
    nose_width = max(1.0, _pt_dist(nose_t[0], nose_t[4]))
    eye_open = 0.5 * (_pt_dist(l_eye[1], l_eye[5]) + _pt_dist(r_eye[2], r_eye[4]))
    brow_gap = 0.5 * (_pt_dist(l_brow[2], l_eye_c) + _pt_dist(r_brow[2], r_eye_c))
    mouth_width = max(1.0, _pt_dist(t_lip[0], t_lip[6]))
    lip_height = max(1.0, _pt_dist(t_lip[3], b_lip[3]))
    chin_drop = max(1.0, _pt_dist(b_lip[3], chin[8]))

    return {
        "eye_brow": (
            round(eye_span / jaw_width, 4),
            round(eye_open / eye_span, 4),
            round(brow_gap / nose_len, 4),
        ),
        "jaw_shape": (
            round(face_height / jaw_width, 4),
            round(lower_jaw / jaw_width, 4),
            round(chin_drop / face_height, 4),
        ),
        "nose_mid": (
            round(nose_len / face_height, 4),
            round(nose_width / eye_span, 4),
        ),
        "mouth_lower": (
            round(mouth_width / lower_jaw, 4),
            round(lip_height / mouth_width, 4),
            round(chin_drop / nose_len, 4),
        ),
    }


def describe_landmark_summary(
    profile: dict[str, tuple[float, ...]] | None,
) -> dict[str, str]:
    """Generates plain-language physical facial descriptors from facial proportions."""
    if not profile:
        return {}
    out: dict[str, str] = {}

    eye_brow = profile.get("eye_brow")
    if eye_brow and len(eye_brow) >= 3:
        eye_span_r, eye_open_r, brow_gap_r = eye_brow[0], eye_brow[1], eye_brow[2]
        spacing = "Wide-set" if eye_span_r >= 0.47 else ("Close-set" if eye_span_r <= 0.42 else "Balanced-set")
        openness = "expressive open eyes" if eye_open_r >= 0.24 else "relaxed eye shape"
        brow = "elevated brow arch" if brow_gap_r >= 0.34 else "low natural brow framing"
        out["eye_brow"] = f"{spacing}, {openness} with {brow}."

    jaw_shape = profile.get("jaw_shape")
    if jaw_shape and len(jaw_shape) >= 3:
        fh_jw, lower_jw, chin_r = jaw_shape[0], jaw_shape[1], jaw_shape[2]
        if fh_jw >= 1.24:
            contour = "Elongated oval contour"
        elif lower_jw >= 0.78:
            contour = "Structured, fuller jawline"
        else:
            contour = "Balanced cheekbone-to-jaw taper"
        chin_desc = "prominent defined chin" if chin_r >= 0.31 else "smooth tapered chin"
        out["jaw_shape"] = f"{contour} with a {chin_desc}."

    nose_mid = profile.get("nose_mid")
    if nose_mid and len(nose_mid) >= 2:
        nose_len_r, nose_w_r = nose_mid[0], nose_mid[1]
        bridge = "lengthened nose bridge" if nose_len_r >= 0.41 else "compact mid-face nose bridge"
        width_desc = "refined narrow nostrils" if nose_w_r <= 0.42 else "balanced nostril width"
        out["nose_mid"] = f"{bridge.capitalize()} paired with {width_desc}."

    mouth_lower = profile.get("mouth_lower")
    if mouth_lower and len(mouth_lower) >= 3:
        mw_r, lip_h_r, _ = mouth_lower[0], mouth_lower[1], mouth_lower[2]
        lips = "fuller balanced lips" if lip_h_r >= 0.28 else "crisp thin-to-medium lips"
        smile = "wider natural smile span" if mw_r >= 0.56 else "compact lower-face mouth span"
        out["mouth_lower"] = f"{lips.capitalize()} and {smile}."

    return out


def compare_landmark_profiles(
    user_prof: dict[str, tuple[float, ...]] | None,
    cand_prof: dict[str, tuple[float, ...]] | None,
) -> list[dict[str, object]]:
    """Compares two physical facial proportion profiles and returns traits sorted strongest-first."""
    if not user_prof or not cand_prof:
        return []

    region_meta = (
        ("eye_brow", "Eye & Brow Frame", "close alignment in eye spacing, upper-lid openness & brow arch"),
        ("jaw_shape", "Jaw & Face Contour", "matching face length, cheekbone breadth & lower jawline taper"),
        ("nose_mid", "Nose & Mid-Face", "harmonious nose bridge height & mid-face width"),
        ("mouth_lower", "Mouth & Lower Third", "aligned lip fullness, smile width & chin balance"),
    )
    results: list[dict[str, object]] = []
    for key, label, desc in region_meta:
        u_vals = user_prof.get(key)
        c_vals = cand_prof.get(key)
        if not u_vals or not c_vals or len(u_vals) != len(c_vals):
            continue
        diff = float(np.mean(np.abs(np.asarray(u_vals) - np.asarray(c_vals))))
        pct = int(round(max(52.0, min(98.0, 100.0 * float(np.exp(-2.8 * diff))))))
        qualifier = "Strong" if pct >= 88 else ("Noticeable" if pct >= 78 else "Moderate")
        results.append(
            {
                "region": key,
                "label": label,
                "pct": pct,
                "detail": f"{qualifier} match in {desc}.",
            }
        )

    results.sort(key=lambda item: (-int(item["pct"]), str(item["label"])))
    return results
