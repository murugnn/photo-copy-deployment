"""Build gallery reference curves from the same cosine scores used by PhotoCopy."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from face_utils import (
    GENDER_LIST,
    INDEX_FILE,
    STANDARD_SFACE_WEIGHT,
    FaceIndex,
    load_bundled_portraits,
    person_key,
)

GALLERY_MARKERS = ("indian", "hindi", "tamil", "telugu", "malayalam", "kannada", "marathi", "bengali")
REFERENCE_QUANTILES = ((0.50, 26), (0.95, 48))
SHORTLIST_QUANTILES = ((0.05, 60), (0.50, 74), (0.90, 86), (0.99, 94))


def build_reference_curves(index: FaceIndex) -> tuple[dict[str, dict], int]:
    rng = np.random.default_rng(20270104)
    # Bundled portraits are reserved for checking the curves with real uploads.
    holdout = {person_key(record["name"]) for record in load_bundled_portraits().values()}
    people = np.asarray(index.person_keys)
    gender = np.asarray(index.genders)
    usable = (people != "") & ~np.isin(people, list(holdout))
    groups = {label: np.flatnonzero(usable & (gender == label)) for label in GENDER_LIST}

    queries = []
    representatives = {}
    for label, rows in groups.items():
        _, first = np.unique(people[rows], return_index=True)
        representatives[label] = rows[first]
        shuffled = rng.permutation(rows)
        _, first_shuffled = np.unique(people[shuffled], return_index=True)
        strata = {True: [], False: []}
        for i in shuffled[first_shuffled]:
            indian = any(marker in index.sources[i].casefold() for marker in GALLERY_MARKERS)
            strata[indian].append(int(i))
        for population in strata.values():
            if len(population) < 128:
                raise ValueError("The reference set needs at least 128 identities per sampling group.")
            queries.extend(rng.choice(population, size=128, replace=False))

    background = defaultdict(list)
    shortlist = defaultdict(list)
    for i in queries:
        source_group = gender[i]
        other_group = "Female" if source_group == "Male" else "Male"
        query = index.encodings[i]
        geometry = query.copy()
        geometry[128:] = 0
        appearance = query.copy()
        appearance[:128] = 0
        standard = index._query_similarities(query, sface_weight=STANDARD_SFACE_WEIGHT)[0]
        cross = index._query_similarities(query, neutral=True)[0]
        dlib = index._query_similarities(geometry)[0]
        sface = index._query_similarities(appearance)[0]

        for mode, target, scores in (
            ("standard", source_group, standard),
            ("cross_gender", other_group, cross),
            ("geometry_standard", source_group, dlib),
            ("geometry_cross_gender", other_group, dlib),
            ("appearance_standard", source_group, sface),
            ("appearance_cross_gender", other_group, sface),
        ):
            rows = groups[target]
            rows = rows[people[rows] != people[i]]
            random_pool = representatives[target]
            random_pool = random_pool[people[random_pool] != people[i]]
            background[mode].extend(scores[rng.choice(random_pool, size=48, replace=False)])
            neighbors = index._rank_candidates(rows, scores, top_k=10, diversity_threshold=0.72)
            if len(neighbors) != 10:
                raise ValueError("The reference gallery could not provide 10 distinct neighbors.")
            shortlist[mode].extend(score for score, _ in neighbors)

    profiles = {}
    for mode in sorted(background):
        knots = [[-1.0, 0]]
        for sample, quantiles in (
            (background[mode], REFERENCE_QUANTILES), (shortlist[mode], SHORTLIST_QUANTILES)
        ):
            knots.extend([round(float(np.quantile(sample, quantile)), 6), score] for quantile, score in quantiles)
        knots.append([1.0, 100])
        if any(right[0] <= left[0] for left, right in zip(knots, knots[1:])):
            raise ValueError(f"The measurements for {mode} overlap across reference bands.")
        profiles[mode] = {
            "knots": knots,
            "background_pairs": len(background[mode]),
            "shortlist_pairs": len(shortlist[mode]),
        }
    return profiles, len(queries)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=Path(INDEX_FILE))
    parser.add_argument("--manifest", type=Path, default=Path("remote_faces.json"))
    args = parser.parse_args()
    if not args.manifest.is_file():
        parser.error("The source-label manifest is required.")
    index = FaceIndex.load(index_path=args.index, remote_only=True, manifest_path=args.manifest)
    if index is None or index.engine_mode != "dual" or index.gender_weights is None:
        parser.error("A dual-engine remote index with collection labels and the projection is required.")
    profiles, samples = build_reference_curves(index)
    output = args.index.with_name("score_calibration.json")
    payload = {
        "version": 1,
        "index_sha256": hashlib.sha256(args.index.read_bytes()).hexdigest(),
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "standard_sface_weight": STANDARD_SFACE_WEIGHT,
        "query_identities": samples,
        "profiles": profiles,
    }
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(profiles)} reference curves from {samples} identities to {output}.")


if __name__ == "__main__":
    main()
