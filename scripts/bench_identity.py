"""Identity benchmark on LFW: how well do Detectorv2's identity embeddings and
the default clustering recover who is who?

LFW (13,233 photos of 5,749 people) is downloaded on first use via
scikit-learn. Each photo goes through the real Detectorv2 path — RetinaFace,
the central face's chip, ``forward()`` — so the embeddings are exactly what
``detect()`` produces.

Reports:
  * verification on the standard 6,000 pairs (10-fold accuracy, TAR at fixed FAR)
  * single-pass clustering (``IdentityGallery``) BCubed F at a range of
    thresholds, with the threshold picked on one half of the people and scored
    on the other

Usage:
    python scripts/bench_identity.py                      # ArcFace, default device
    python scripts/bench_identity.py --identity-model facenet --device cuda
    python scripts/bench_identity.py --markdown out.md --cache ~/.cache/lfw
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

FULL_IMAGE = (slice(0, 250), slice(0, 250))
THRESHOLDS = np.round(np.arange(0.2, 0.86, 0.05), 2)


def bcubed_f(truth, predicted):
    """BCubed F-score: per-face precision/recall of 'shares my cluster', averaged."""
    _, t = np.unique(truth, return_inverse=True)
    _, p = np.unique(predicted, return_inverse=True)
    joint = np.zeros((t.max() + 1, p.max() + 1))
    np.add.at(joint, (t, p), 1)
    rows, cols = np.nonzero(joint)
    n = joint[rows, cols]
    precision = (n**2 / joint.sum(axis=0)[cols]).sum() / len(truth)
    recall = (n**2 / joint.sum(axis=1)[rows]).sum() / len(truth)
    return 2 * precision * recall / (precision + recall)


def embed(detector, images, batch_size=64):
    """Identity embeddings for the central face of each ``[N, 250, 250, 3]`` image."""
    from feat.utils import FEAT_IDENTITY_COLUMNS

    out = []
    for start in range(0, len(images), batch_size):
        x = torch.from_numpy(images[start : start + batch_size]).permute(0, 3, 1, 2)
        x = x.contiguous() * 255.0
        boxes = []
        for face in detector.detect_faces(x, face_detection_threshold=0.5):
            b = face["boxes"].cpu()
            if torch.isnan(b).any():  # no detection: fall back to LFW's central region
                boxes.append(torch.tensor([[75.0, 65.0, 175.0, 190.0]]))
                continue
            centres = (b[:, :2] + b[:, 2:]) / 2
            boxes.append(b[(centres - 125).norm(dim=1).argmin()][None])
        n = len(boxes)
        batch = {
            "Image": x,
            "Scale": torch.ones(n),
            "Padding": {k: torch.zeros(n) for k in ("Left", "Top", "Right", "Bottom")},
            "FileName": [""] * n,
        }
        df = detector.forward(detector.crop_faces_from_boxes(x, boxes), batch)
        out.append(df[FEAT_IDENTITY_COLUMNS[1:]].to_numpy(dtype=np.float32))
    emb = np.concatenate(out)
    return emb / np.linalg.norm(emb, axis=1, keepdims=True)


def verification(emb, same):
    from sklearn.metrics import roc_curve

    pairs = emb.reshape(-1, 2, emb.shape[1])
    sim = (pairs[:, 0] * pairs[:, 1]).sum(axis=1)
    same = same.astype(bool)
    folds = np.arange(len(sim)) // (len(sim) // 10)
    grid = np.linspace(-0.2, 0.9, 441)
    accuracy = []
    for fold in range(10):
        train, test = folds != fold, folds == fold
        best = grid[np.argmax([((sim[train] >= g) == same[train]).mean() for g in grid])]
        accuracy.append(((sim[test] >= best) == same[test]).mean())
    fpr, tpr, _ = roc_curve(same, sim)
    return {
        "accuracy": float(np.mean(accuracy)),
        "tar_at_far_1e-2": float(np.interp(0.01, fpr, tpr)),
        "tar_at_far_1e-3": float(np.interp(0.001, fpr, tpr)),
        "same_p5": float(np.percentile(sim[same], 5)),
        "different_p99": float(np.percentile(sim[~same], 99)),
    }


def clustering(emb, people, seed=0):
    from feat.utils.stats import IdentityGallery

    ids = np.unique(people)
    np.random.default_rng(seed).shuffle(ids)
    tune = np.isin(people, ids[: len(ids) // 2])
    score = lambda mask, thr: bcubed_f(  # noqa: E731
        people[mask], IdentityGallery(thr).assign(emb[mask])
    )
    tuned = [score(tune, t) for t in THRESHOLDS]
    held_out = [score(~tune, t) for t in THRESHOLDS]
    return {
        "best_threshold": float(THRESHOLDS[int(np.argmax(tuned))]),
        "held_out_f_at_best": float(held_out[int(np.argmax(tuned))]),
        "held_out_f_by_threshold": dict(zip(THRESHOLDS.tolist(), map(float, held_out))),
        "n_faces": int((~tune).sum()),
        "n_people": int(len(ids) - len(ids) // 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--identity-model", default="arcface", choices=["arcface", "facenet"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--cache", default=str(Path.home() / "scikit_learn_data"))
    parser.add_argument("--markdown", default=None, help="also write the report here")
    args = parser.parse_args()

    from sklearn.datasets import fetch_lfw_pairs, fetch_lfw_people

    import feat
    from feat import Detectorv2
    from feat.utils.stats import default_identity_threshold

    detector = Detectorv2(device=args.device, identity_model=args.identity_model)
    kwargs = dict(color=True, resize=1.0, slice_=FULL_IMAGE, data_home=args.cache)

    start = time.time()
    pairs = fetch_lfw_pairs(subset="10_folds", **kwargs)
    ver = verification(embed(detector, pairs.pairs.reshape(-1, 250, 250, 3)), pairs.target)
    people = fetch_lfw_people(min_faces_per_person=1, **kwargs)
    clu = clustering(embed(detector, people.images), people.target)

    default = default_identity_threshold(args.identity_model)
    lines = [
        f"# Identity benchmark (LFW) — py-feat {feat.__version__}",
        "",
        f"Detectorv2, identity model `{args.identity_model}`, device `{detector.device}`, "
        f"{time.time() - start:.0f} s.",
        "",
        "## Verification (6,000 pairs, 10-fold)",
        "",
        "| Accuracy | TAR @ FAR 1% | TAR @ FAR 0.1% | Same-person 5th pct | Different-person 99th pct |",
        "|---|---|---|---|---|",
        f"| {100 * ver['accuracy']:.2f}% | {100 * ver['tar_at_far_1e-2']:.1f}% | "
        f"{100 * ver['tar_at_far_1e-3']:.1f}% | {ver['same_p5']:.2f} | {ver['different_p99']:.2f} |",
        "",
        f"## Clustering (single pass, {clu['n_faces']} held-out faces of {clu['n_people']} people)",
        "",
        f"Best threshold on the tuning half: {clu['best_threshold']} "
        f"(held-out BCubed F {clu['held_out_f_at_best']:.3f}). Library default: {default}.",
        "",
        "| Threshold | " + " | ".join(str(t) for t in clu["held_out_f_by_threshold"]) + " |",
        "|---|" + "---|" * len(THRESHOLDS),
        "| BCubed F | " + " | ".join(f"{v:.3f}" for v in clu["held_out_f_by_threshold"].values()) + " |",
        "",
    ]
    report = "\n".join(lines)
    print(report)
    if args.markdown:
        Path(args.markdown).write_text(report)


if __name__ == "__main__":
    main()
