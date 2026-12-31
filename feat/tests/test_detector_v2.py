"""Tests for Detectorv2 (RetinaFace + v2.5 multitask model + ArcFace).

These hit the network on first run (downloads py-feat/face_multitask_v2 +
arcface_r50 + the timm backbone). Kept lightweight: one single-face and one
multi-face image, plus schema + value-range + batch-consistency checks.
"""
import os

import numpy as np
import pandas as pd
import pytest
import torch

from feat import Detectorv2
from feat.data import Fex
from feat.utils.io import get_test_data_path
from feat.utils import MP_BLENDSHAPE_NAMES
from feat.multitask import (
    AU_COLUMNS_V2,
    EMOTION_COLUMNS_V2,
    VA_COLUMNS_V2,
    MESH_COLUMNS_V2,
)

_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="module")
def detector():
    return Detectorv2(device=_DEVICE)


def test_init(detector):
    assert detector.info["face_model"] == "retinaface"
    assert detector.info["identity_model"] == "arcface"
    assert detector.multitask is not None


def test_single_face_schema(detector, single_face_img):
    fex = detector.detect(single_face_img, progress_bar=False)
    assert isinstance(fex, Fex)
    assert len(fex) == 1
    assert fex.columns.duplicated().sum() == 0
    for col in AU_COLUMNS_V2 + EMOTION_COLUMNS_V2 + VA_COLUMNS_V2:
        assert col in fex.columns
    assert all(c in fex.columns for c in ["gaze_pitch", "gaze_yaw", "gaze_angle"])
    assert all(c in fex.columns for c in ["Pitch", "Roll", "Yaw", "X", "Y", "Z"])
    assert sum(c.startswith("Identity_") for c in fex.columns) == 512
    assert sum(c in MESH_COLUMNS_V2 for c in fex.columns) == len(MESH_COLUMNS_V2)
    # v2.5: 52 MediaPipe/ARKit blendshape columns + the .blendshapes accessor
    assert all(c in fex.columns for c in MP_BLENDSHAPE_NAMES)
    assert fex.blendshapes.shape == (1, 52)


def test_single_face_values(detector, single_face_img):
    fex = detector.detect(single_face_img, progress_bar=False)
    emo = fex[EMOTION_COLUMNS_V2].iloc[0].to_numpy(dtype=float)
    # Softmax runs under bf16 autocast by default, so the sum is 1.0 only to
    # bf16 precision (~1e-2), not fp32.
    assert np.isclose(emo.sum(), 1.0, atol=2e-2)
    aus = fex[AU_COLUMNS_V2].iloc[0].to_numpy(dtype=float)
    assert aus.min() >= 0.0 and aus.max() <= 1.0
    assert -1.0 <= float(fex["valence"].iloc[0]) <= 1.0
    assert -1.0 <= float(fex["arousal"].iloc[0]) <= 1.0
    assert fex["Identity_1"].notna().iloc[0]
    bs = fex.blendshapes.iloc[0].to_numpy(dtype=float)
    assert bs.min() >= 0.0 and bs.max() <= 1.0
    # blendshape_columns must survive extract_* metadata rewrite (like AUs)
    assert fex.extract_mean().blendshapes.shape == (1, 52)


def test_landmarks_inside_facebox(detector, single_face_img):
    """The dlib-68 block (derived from the 478 mesh) must land within the
    detected facebox AND fill it — guards the mesh->original-frame transform.

    Two bounds, both load-bearing:
    * inside (+/-5% margin): a looser bound hid an axis-major/interleaved
      scramble bug that put landmarks ~48px off on non-square crops.
    * span (>=50% of box width, >=40% of box height): the v2.5 mesh head emits
      NORMALIZED [0,1] coords; the legacy ``mesh/224 + 16/256`` decode collapsed
      the whole mesh to ~0.06 of the box (a dot) which still passed the inside
      bound. The span bound makes that collapse fail. dlib-68 covers ~85% of
      width but only ~63% of height (it excludes the forehead the box includes).
    """
    fex = detector.detect(single_face_img, progress_bar=False)
    xs = fex[[f"x_{i}" for i in range(68)]].iloc[0].to_numpy(dtype=float)
    ys = fex[[f"y_{i}" for i in range(68)]].iloc[0].to_numpy(dtype=float)
    x0 = float(fex["FaceRectX"].iloc[0])
    y0 = float(fex["FaceRectY"].iloc[0])
    w = float(fex["FaceRectWidth"].iloc[0])
    h = float(fex["FaceRectHeight"].iloc[0])
    inside = (
        (xs >= x0 - 0.05 * w) & (xs <= x0 + 1.05 * w)
        & (ys >= y0 - 0.05 * h) & (ys <= y0 + 1.05 * h)
    )
    assert inside.mean() > 0.9
    assert (xs.max() - xs.min()) >= 0.50 * w
    assert (ys.max() - ys.min()) >= 0.40 * h


def test_no_face_returns_nan_predictions(detector):
    """A face-less image yields one row with NaN facebox AND NaN predictions
    (AU/emotion/identity/landmarks) — not fabricated values from the zeroed
    placeholder crop."""
    import os
    from feat.utils.io import get_test_data_path
    no_face = os.path.join(get_test_data_path(), "free-mountain-vector-01.jpg")
    fex = detector.detect(no_face, progress_bar=False)
    assert fex["FaceRectX"].isna().all()
    assert fex[AU_COLUMNS_V2].isna().all().all()
    assert fex[EMOTION_COLUMNS_V2].isna().all().all()
    assert fex["Identity_1"].isna().all()
    assert fex["x_0"].isna().all()


def test_multi_face(detector, multi_face_img):
    fex = detector.detect(multi_face_img, progress_bar=False)
    assert len(fex) == 5
    assert fex["Identity_1"].notna().all()


def test_batch_size_consistency(detector, single_face_img):
    """Same image twice in one batch should give identical predictions."""
    fex = detector.detect([single_face_img, single_face_img],
                          batch_size=2, output_size=512, progress_bar=False)
    assert len(fex) == 2
    a = fex[AU_COLUMNS_V2].iloc[0].to_numpy(dtype=float)
    b = fex[AU_COLUMNS_V2].iloc[1].to_numpy(dtype=float)
    np.testing.assert_allclose(a, b, atol=1e-4)


def test_arcface_weights_loaded_not_random():
    """Guard the trained-weights load: a bare ``ArcFace(backbone='r50')`` (the
    bug this fixes) ships *random* init, so every construction would embed the
    same face differently. Loaded weights are deterministic — two independent
    loads must agree — and carry real signal (embeddings aren't ~0)."""
    from feat.identity_detectors.arcface.arcface_model import (
        load_arcface_identity_detector,
    )
    torch.manual_seed(0)
    x = torch.rand(2, 3, 112, 112)
    a = load_arcface_identity_detector("cpu")
    b = load_arcface_identity_detector("cpu")
    with torch.no_grad():
        ea = a(x).numpy()
        eb = b(x).numpy()
    np.testing.assert_allclose(ea, eb, atol=1e-5)
    assert np.abs(ea).mean() > 1e-3


def test_crop_faces_from_boxes_shape_and_forward(detector, single_face_img):
    """crop_faces_from_boxes mirrors detect_faces' structure without
    RetinaFace, and forward() consumes it to a populated mesh."""
    from torchvision.io import read_image

    # Get a real face box from a normal detect, then re-crop from it.
    fex = detector.detect(single_face_img, progress_bar=False)
    x = float(fex["FaceRectX"].iloc[0])
    y = float(fex["FaceRectY"].iloc[0])
    w = float(fex["FaceRectWidth"].iloc[0])
    h = float(fex["FaceRectHeight"].iloc[0])
    box = torch.tensor([[x, y, x + w, y + h]], dtype=torch.float32)

    img_t = read_image(single_face_img).unsqueeze(0).float()  # [1,3,H,W], 0-255

    faces_data = detector.crop_faces_from_boxes(img_t, box)
    assert isinstance(faces_data, list) and len(faces_data) == 1
    d = faces_data[0]
    assert set(d) == {"face_id", "faces", "boxes", "new_boxes", "scores", "image_size"}
    assert d["faces"].shape == (1, 3, detector.face_size, detector.face_size)
    assert d["new_boxes"].shape == (1, 4)
    assert d["scores"].shape == (1,)
    assert float(d["scores"][0]) == 1.0  # placeholder confidence

    batch_data = {
        "Image": img_t,
        "Scale": torch.ones(1),
        "Padding": {"Left": torch.zeros(1), "Top": torch.zeros(1),
                    "Right": torch.zeros(1), "Bottom": torch.zeros(1)},
        "FileName": ["x"],
    }
    df = detector.forward(faces_data, batch_data)
    mesh_cols = [c for c in df.columns if c.startswith("mesh_x_")]
    assert len(mesh_cols) == 478
    assert df["mesh_x_0"].notna().all()

    # Box came from detect() with no padding, so the re-cropped mesh should land
    # on essentially the same pixels: centroid within a couple px of the detect()
    # mesh centroid (measured ~0.3px on the v2.5 model). The old 25px bound was
    # loosened to hide the [0,1]-vs-224 decode mismatch; with the resize +
    # normalized decode the two paths agree to sub-pixel.
    cx_detect = fex[[f"mesh_x_{i}" for i in range(478)]].iloc[0].to_numpy(float).mean()
    cx_track = df[[f"mesh_x_{i}" for i in range(478)]].iloc[0].to_numpy(float).mean()
    assert abs(cx_detect - cx_track) < 5.0


@pytest.mark.skipif(not torch.cuda.is_available(),
                    reason="bf16 autocast default is CUDA-only")
def test_bf16_matches_fp32(single_face_img):
    """bf16 autocast is the default on CUDA, but the CPU test run never
    exercises it. Pin the bf16-vs-fp32 agreement (AU within model noise, emotion
    still a valid simplex) so a real bf16 regression can't pass silently."""
    fex16 = Detectorv2(device="cuda", amp=True).detect(
        single_face_img, progress_bar=False)
    fex32 = Detectorv2(device="cuda", amp=False).detect(
        single_face_img, progress_bar=False)
    au16 = fex16[AU_COLUMNS_V2].iloc[0].to_numpy(dtype=float)
    au32 = fex32[AU_COLUMNS_V2].iloc[0].to_numpy(dtype=float)
    np.testing.assert_allclose(au16, au32, atol=0.05)
    emo16 = fex16[EMOTION_COLUMNS_V2].iloc[0].to_numpy(dtype=float)
    assert np.isclose(emo16.sum(), 1.0, atol=2e-2)


# Many faces per batch (issue #384): the per-face models run in bounded groups.


def _count_face_groups(detector, monkeypatch):
    """Record how many faces each multitask / identity call receives."""
    seen = {"multitask": [], "identity": []}
    multitask, identity = detector.multitask, detector.identity_detector.forward

    class Spy:
        def __call__(self, faces):
            seen["multitask"].append(faces.shape[0])
            return multitask(faces)

        def __getattr__(self, name):
            return getattr(multitask, name)

    def identity_spy(faces):
        seen["identity"].append(faces.shape[0])
        return identity(faces)

    monkeypatch.setattr(detector, "multitask", Spy())
    monkeypatch.setattr(detector.identity_detector, "forward", identity_spy)
    return seen


def test_face_batch_size_bounds_model_calls(detector, multi_face_img, monkeypatch):
    """5 faces with face_batch_size=2 -> the models see groups of 2, 2, 1, and
    the Fex is the same as when all 5 go through in one call."""
    # fp32 for the comparison: under CUDA's bf16 autocast a face's output moves
    # by up to ~0.6 px with whichever faces share its call, grouped or not.
    monkeypatch.setattr(detector.multitask, "amp", False)
    whole = detector.detect(multi_face_img, progress_bar=False)

    seen = _count_face_groups(detector, monkeypatch)
    monkeypatch.setattr(detector, "face_batch_size", 2)
    grouped = detector.detect(multi_face_img, progress_bar=False)

    assert seen == {"multitask": [2, 2, 1], "identity": [2, 2, 1]}
    assert len(grouped) == len(whole) == 5
    numeric = whole.select_dtypes("number").columns
    # cuDNN picks kernels per batch size, so CUDA fp32 agrees to ~3e-3, not 1e-4.
    atol = 1e-2 if _DEVICE == "cuda" else 1e-4
    np.testing.assert_allclose(
        grouped[numeric].to_numpy(dtype=float),
        whole[numeric].to_numpy(dtype=float),
        atol=atol, rtol=1e-4,
    )


def test_face_batch_size_validated():
    with pytest.raises(ValueError, match="face_batch_size"):
        Detectorv2(device="cpu", face_batch_size=0)


# Identity: aligned ArcFace crop + calibrated default threshold.


_ONE_PERSON_VIDEO = os.path.join(get_test_data_path(), "WolfgangLanger_Pexels.mp4")


def test_one_person_video_is_one_identity(detector):
    """The old default (unaligned crop, threshold 0.8) split this one-person
    clip into 11 identities."""
    fex = detector.detect(_ONE_PERSON_VIDEO, data_type="video", skip_frames=24,
                          batch_size=4, progress_bar=False)
    assert len(fex) >= 15
    assert fex["Identity"].nunique() == 1

    # Every face is close to the person's mean embedding once the crop is aligned.
    emb = fex.identity_embeddings.to_numpy(dtype=float)
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    centre = emb.mean(axis=0)
    assert (emb @ (centre / np.linalg.norm(centre))).min() > 0.5


def test_identities_assigned_per_batch_match_a_single_pass(detector, multi_face_img):
    """detect() labels identities batch by batch; recomputing over the finished
    Fex in one pass gives the same labels."""
    video = detector.detect(_ONE_PERSON_VIDEO, data_type="video", skip_frames=24,
                            batch_size=4, progress_bar=False)
    assert list(video["Identity"]) == list(video.compute_identities()["Identity"])
    image = detector.detect(multi_face_img, progress_bar=False)
    assert sorted(image["Identity"]) == [f"Person_{i}" for i in range(5)]
    assert list(image["Identity"]) == list(image.compute_identities()["Identity"])


# Result storage: spill to a memory-mapped file, save=, Fex.write.


def test_detect_spilled_and_saved_matches_in_memory(detector, tmp_path, monkeypatch):
    from feat.utils.io import read_feat

    kwargs = dict(data_type="video", skip_frames=40, batch_size=5, progress_bar=False)
    in_memory = detector.detect(_ONE_PERSON_VIDEO, **kwargs)

    monkeypatch.setenv("PYFEAT_SPILL_GB", "0")
    monkeypatch.setenv("PYFEAT_TMPDIR", str(tmp_path))
    out = tmp_path / "run.parquet"
    spilled = detector.detect(_ONE_PERSON_VIDEO, save=out, **kwargs)
    pd.testing.assert_frame_equal(pd.DataFrame(spilled), pd.DataFrame(in_memory))
    assert spilled.aus.shape == in_memory.aus.shape

    saved = read_feat(out)
    pd.testing.assert_frame_equal(pd.DataFrame(saved), pd.DataFrame(in_memory))
    assert saved.au_columns == in_memory.au_columns
    assert saved.detector == "Detectorv2"

    with pytest.raises(TypeError):
        detector.detect(_ONE_PERSON_VIDEO, save_path=out, **kwargs)
