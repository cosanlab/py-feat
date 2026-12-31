"""Detectorv1 runs its per-face models in bounded groups (issue #384)."""

import numpy as np
import pytest
import torch

from feat import Detectorv1
from feat.utils import run_in_face_groups


def test_run_in_face_groups_joins_in_face_order():
    faces = torch.arange(7.0).view(7, 1)
    sizes = []

    def model(group):
        sizes.append(group.shape[0])
        return group * 2

    out = run_in_face_groups(model, faces, 3)
    assert sizes == [3, 3, 1]
    torch.testing.assert_close(out, faces * 2)


def test_run_in_face_groups_tuple_and_numpy_outputs():
    faces = torch.arange(5.0).view(5, 1)
    a, b = run_in_face_groups(lambda g: (g.numpy() + 1, g.numpy() - 1), faces, 2)
    np.testing.assert_array_equal(a, faces.numpy() + 1)
    np.testing.assert_array_equal(b, faces.numpy() - 1)


def test_face_batch_size_bounds_model_calls(multi_face_img, monkeypatch):
    """5 faces with face_batch_size=2: every per-face model sees 2, 2, 1 faces
    and the Fex matches the one-call result."""
    detector = Detectorv1(device="cpu")
    whole = detector.detect(multi_face_img, progress_bar=False)

    seen = {}

    def spy(owner, attr, label):
        real = getattr(owner, attr)

        def wrapped(faces):
            seen.setdefault(label, []).append(faces.shape[0])
            return real(faces)

        monkeypatch.setattr(owner, attr, wrapped)

    spy(detector.landmark_detector, "forward", "landmark")
    spy(detector.emotion_detector, "forward", "emotion")
    spy(detector.identity_detector, "forward", "identity")
    spy(detector, "gaze_detector", "gaze")
    monkeypatch.setattr(detector, "face_batch_size", 2)
    grouped = detector.detect(multi_face_img, progress_bar=False)

    assert seen == {k: [2, 2, 1] for k in ("landmark", "emotion", "identity", "gaze")}
    assert len(grouped) == len(whole) == 5
    numeric = whole.select_dtypes("number").columns
    np.testing.assert_allclose(
        grouped[numeric].to_numpy(dtype=float),
        whole[numeric].to_numpy(dtype=float),
        atol=1e-4,
        rtol=1e-4,
    )


def test_face_batch_size_validated():
    with pytest.raises(ValueError, match="face_batch_size"):
        Detectorv1(device="cpu", face_batch_size=0)
