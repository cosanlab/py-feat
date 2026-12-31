import numpy as np
import pytest
import torch
import torch.nn.functional as F
from skimage.feature import hog as skimage_hog
from torchvision.io import read_image
from feat.transforms import Rescale
from feat.utils.image_operations import (
    HOGLayer,
    ARCFACE_TEMPLATE_112,
    align_faces_to_arcface_template,
    arcface_points_from_mesh478,
    extract_face_from_bbox_torch,
    extract_face_square_pad_torch,
)
from torchvision.transforms import Compose
from feat.data import ImageDataset


def test_rescale_single_image(single_face_img):
    img = read_image(single_face_img)

    # Test Int
    for scale in [0.5, 1.0, 2]:
        output_size = int(img.shape[-1] * scale)

        transform = Compose(
            [Rescale(output_size, preserve_aspect_ratio=False, padding=False)]
        )
        transformed_img = transform(img)

        assert transformed_img["Image"].shape[-1] == img.shape[-1] * scale
        assert transformed_img["Image"].shape[-2] == img.shape[-2] * scale
        assert transformed_img["Scale"] == scale
        for x in ["Left", "Top", "Right", "Bottom"]:
            assert transformed_img["Padding"][x] == 0

        transform = Compose(
            [Rescale(output_size, preserve_aspect_ratio=True, padding=False)]
        )
        transformed_img = transform(img)

        assert transformed_img["Image"].shape[-1] == img.shape[-1] * scale
        assert transformed_img["Image"].shape[-2] == img.shape[-2] * scale
        assert transformed_img["Scale"] == scale
        for x in ["Left", "Top", "Right", "Bottom"]:
            assert transformed_img["Padding"][x] == 0

        transform = Compose(
            [Rescale(output_size, preserve_aspect_ratio=True, padding=True)]
        )
        transformed_img = transform(img)

        assert transformed_img["Image"].shape[-1] == output_size
        assert transformed_img["Image"].shape[-2] == output_size
        assert transformed_img["Scale"] == scale
        assert transformed_img["Padding"]["Top"] + transformed_img["Padding"][
            "Bottom"
        ] == (output_size - img.shape[-2] * scale)
        assert (
            transformed_img["Padding"]["Left"] + transformed_img["Padding"]["Right"] == 0
        )

    # Test Tuple
    for scale in [0.5, 1.0, 2]:
        output_size = tuple((np.array(img.shape[1:]) * scale).astype(int))

        transform = Compose(
            [Rescale(output_size, preserve_aspect_ratio=False, padding=False)]
        )
        transformed_img = transform(img)

        assert transformed_img["Image"].shape[-1] == img.shape[-1] * scale
        assert transformed_img["Image"].shape[-2] == img.shape[-2] * scale
        assert transformed_img["Scale"] == scale
        for x in ["Left", "Top", "Right", "Bottom"]:
            assert transformed_img["Padding"][x] == 0

        transform = Compose(
            [Rescale(output_size, preserve_aspect_ratio=True, padding=False)]
        )
        transformed_img = transform(img)

        assert transformed_img["Image"].shape[-1] == img.shape[-1] * scale
        assert transformed_img["Image"].shape[-2] == img.shape[-2] * scale
        assert transformed_img["Scale"] == scale
        for x in ["Left", "Top", "Right", "Bottom"]:
            assert transformed_img["Padding"][x] == 0

        output_size = (600 * scale, img.shape[-1] * scale)
        transform = Compose(
            [Rescale(output_size, preserve_aspect_ratio=True, padding=True)]
        )
        transformed_img = transform(img)
        assert transformed_img["Image"].shape[1] == output_size[0]
        assert transformed_img["Image"].shape[2] == output_size[1]
        assert transformed_img["Scale"] == scale
        assert transformed_img["Padding"]["Top"] + transformed_img["Padding"][
            "Bottom"
        ] == (600 * scale - img.shape[1] * scale)
        assert (
            transformed_img["Padding"]["Left"] + transformed_img["Padding"]["Right"] == 0
        )


def test_imagedataset(single_face_img):
    n_img = 10
    image_file_list = [single_face_img] * n_img

    img_data = ImageDataset(
        image_file_list, output_size=None, preserve_aspect_ratio=False, padding=False
    )
    assert len(img_data) == n_img
    img = img_data[0]["Image"]

    # Test Int
    for scale in [0.5, 1.0, 2]:
        output_size = int(img.shape[-1] * scale)

        img_data = ImageDataset(
            image_file_list,
            output_size=output_size,
            preserve_aspect_ratio=False,
            padding=False,
        )
        assert len(img_data) == n_img
        transformed_img = img_data[0]
        assert transformed_img["Image"].shape[-1] == img.shape[-1] * scale
        assert transformed_img["Image"].shape[-2] == img.shape[-2] * scale
        assert transformed_img["Scale"] == scale
        for x in ["Left", "Top", "Right", "Bottom"]:
            assert transformed_img["Padding"][x] == 0

        img_data = ImageDataset(
            image_file_list,
            output_size=output_size,
            preserve_aspect_ratio=True,
            padding=False,
        )
        assert len(img_data) == n_img
        transformed_img = img_data[0]
        assert transformed_img["Image"].shape[-1] == img.shape[-1] * scale
        assert transformed_img["Image"].shape[-2] == img.shape[-2] * scale
        assert transformed_img["Scale"] == scale
        for x in ["Left", "Top", "Right", "Bottom"]:
            assert transformed_img["Padding"][x] == 0

        img_data = ImageDataset(
            image_file_list,
            output_size=output_size,
            preserve_aspect_ratio=False,
            padding=True,
        )
        assert len(img_data) == n_img
        transformed_img = img_data[0]
        assert transformed_img["Image"].shape[-1] == output_size
        assert transformed_img["Image"].shape[-2] == output_size
        assert transformed_img["Scale"] == scale
        assert transformed_img["Padding"]["Top"] + transformed_img["Padding"][
            "Bottom"
        ] == (output_size - img.shape[-2] * scale)
        assert (
            transformed_img["Padding"]["Left"] + transformed_img["Padding"]["Right"] == 0
        )

    # Test Tuple
    for scale in [0.5, 1.0, 2]:
        output_size = tuple((np.array(img.shape[1:]) * scale).astype(int))

        img_data = ImageDataset(
            image_file_list,
            output_size=output_size,
            preserve_aspect_ratio=False,
            padding=False,
        )
        assert len(img_data) == n_img
        transformed_img = img_data[0]
        assert transformed_img["Image"].shape[-1] == img.shape[-1] * scale
        assert transformed_img["Image"].shape[-2] == img.shape[-2] * scale
        assert transformed_img["Scale"] == scale
        for x in ["Left", "Top", "Right", "Bottom"]:
            assert transformed_img["Padding"][x] == 0

        img_data = ImageDataset(
            image_file_list,
            output_size=output_size,
            preserve_aspect_ratio=True,
            padding=False,
        )
        assert len(img_data) == n_img
        transformed_img = img_data[0]
        assert transformed_img["Image"].shape[-1] == img.shape[-1] * scale
        assert transformed_img["Image"].shape[-2] == img.shape[-2] * scale
        assert transformed_img["Scale"] == scale
        for x in ["Left", "Top", "Right", "Bottom"]:
            assert transformed_img["Padding"][x] == 0

        output_size = (600 * scale, img.shape[-1] * scale)
        img_data = ImageDataset(
            image_file_list,
            output_size=output_size,
            preserve_aspect_ratio=True,
            padding=True,
        )
        assert len(img_data) == n_img
        transformed_img = img_data[0]
        assert transformed_img["Image"].shape[1] == output_size[0]
        assert transformed_img["Image"].shape[2] == output_size[1]
        assert transformed_img["Scale"] == scale
        assert transformed_img["Padding"]["Top"] + transformed_img["Padding"][
            "Bottom"
        ] == (600 * scale - img.shape[1] * scale)
        assert (
            transformed_img["Padding"]["Left"] + transformed_img["Padding"]["Right"] == 0
        )


# TODO: write me
def test_registration():
    pass


# TODO: write me
def test_extract_face_from_bbox():
    pass


# TODO: write me
def test_extract_face_from_landmarks():
    pass


# TODO: write me
def test_convert68to49():
    pass


# TODO: write me
def test_align_face():
    pass


# TODO: write me
def test_BBox_class():
    pass


# TODO: write me
def test_convert_image_to_tensor():
    pass


# TODO: write me
def test_convert_color_vector_to_tensor():
    pass


# TODO: write me
def test_mask_image():
    pass


# TODO: write me
def test_convert_to_euler():
    pass


# TODO: write me
def test_py_cpu_nms():
    pass


# TODO: write me
def test_decode():
    pass


def _skimage_reference(img_chw_float, *, orientations, pixels_per_cell, cells_per_block, block_norm):
    """skimage.feature.hog operates on HxWxC float images; mirror the call
    extract_hog_features makes (channel_axis=-1, default L2-Hys block norm)."""
    img_hwc = img_chw_float.permute(1, 2, 0).cpu().numpy()
    return skimage_hog(
        img_hwc,
        orientations=orientations,
        pixels_per_cell=pixels_per_cell,
        cells_per_block=cells_per_block,
        block_norm=block_norm,
        visualize=False,
        channel_axis=-1,
        feature_vector=True,
    )


@pytest.mark.parametrize("block_norm", ["L1", "L1-sqrt", "L2", "L2-Hys"])
def test_HOGLayer_matches_skimage(block_norm):
    """HOGLayer must produce the same feature vector as skimage.feature.hog
    for the parameter set used by extract_hog_features (orientations=8,
    pixels_per_cell=(8,8), cells_per_block=(2,2), channel_axis=-1)."""
    torch.manual_seed(0)
    batch = torch.rand(2, 3, 112, 112)

    expected = np.stack(
        [
            _skimage_reference(
                batch[i],
                orientations=8,
                pixels_per_cell=(8, 8),
                cells_per_block=(2, 2),
                block_norm=block_norm,
            )
            for i in range(batch.shape[0])
        ]
    )

    layer = HOGLayer(
        orientations=8,
        pixels_per_cell=8,
        cells_per_block=2,
        block_normalization=block_norm,
        feature_vector=True,
        device="cpu",
    )
    actual = layer(batch).cpu().numpy()

    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)


def test_HOGLayer_handles_3_channel_input():
    """Calling HOGLayer with an RGB face crop must not raise. (The current
    Sobel weight has shape [2, 1, 3, 3] with groups=1, which expects a
    1-channel tensor and errors on RGB inputs.)"""
    torch.manual_seed(0)
    batch = torch.rand(1, 3, 112, 112)
    layer = HOGLayer(
        orientations=8,
        pixels_per_cell=8,
        cells_per_block=2,
        block_normalization="L2-Hys",
        feature_vector=True,
        device="cpu",
    )
    out = layer(batch)
    assert out.ndim == 2
    assert out.shape[0] == 1
    assert torch.isfinite(out).all()


def test_HOGLayer_matches_skimage_grayscale():
    """Single-channel (grayscale) input must also match skimage."""
    torch.manual_seed(0)
    batch = torch.rand(2, 1, 112, 112)
    expected = np.stack(
        [
            skimage_hog(
                batch[i, 0].cpu().numpy(),
                orientations=8,
                pixels_per_cell=(8, 8),
                cells_per_block=(2, 2),
                block_norm="L2-Hys",
                visualize=False,
                feature_vector=True,
            )
            for i in range(batch.shape[0])
        ]
    )
    layer = HOGLayer(
        orientations=8,
        pixels_per_cell=8,
        cells_per_block=2,
        block_normalization="L2-Hys",
        feature_vector=True,
        device="cpu",
    )
    actual = layer(batch).cpu().numpy()
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)


def test_HOGLayer_feature_vector_false_returns_block_grid():
    """With feature_vector=False the layer should return the unflattened
    block grid in skimage's layout:
    [N, n_blocks_row, n_blocks_col, b_row, b_col, orientations]."""
    torch.manual_seed(0)
    batch = torch.rand(1, 3, 112, 112)
    layer = HOGLayer(
        orientations=8,
        pixels_per_cell=8,
        cells_per_block=2,
        block_normalization="L2-Hys",
        feature_vector=False,
        device="cpu",
    )
    out = layer(batch)
    # 112 / 8 = 14 cells per side; 14 - 2 + 1 = 13 blocks per side.
    # skimage's `normalized_blocks` shape:
    # (n_blocks_row, n_blocks_col, b_row, b_col, orientations).
    assert out.shape == (1, 13, 13, 2, 2, 8)


# extract_face_from_bbox_torch — batched mode tests


def _solid_color_frames():
    """Build a [3, 3, 100, 100] tensor where frame i is a solid value (i+1)."""
    frames = torch.zeros((3, 3, 100, 100), dtype=torch.float32)
    for i in range(3):
        frames[i] = float(i + 1)
    return frames


def test_extract_face_default_indexing_b1_n_many():
    """Single-frame, multi-face: every face crop should sample from frame 0."""
    frame = _solid_color_frames()[0:1]  # shape [1, 3, 100, 100], all 1.0
    bboxes = torch.tensor(
        [[10.0, 10.0, 30.0, 30.0], [50.0, 50.0, 70.0, 70.0], [60.0, 10.0, 80.0, 30.0]],
    )
    crops, _ = extract_face_from_bbox_torch(frame, bboxes, face_size=16)
    assert crops.shape == (3, 3, 16, 16)
    # All crops are from frame 0 (value 1.0).
    assert torch.allclose(crops, torch.ones_like(crops))


def test_extract_face_explicit_frame_idx():
    """Multi-frame: each face must sample from its own frame_idx."""
    frames = _solid_color_frames()  # [3, 3, 100, 100], values 1.0, 2.0, 3.0
    bboxes = torch.tensor(
        [
            [10.0, 10.0, 30.0, 30.0],
            [50.0, 50.0, 70.0, 70.0],
            [10.0, 10.0, 30.0, 30.0],
            [50.0, 50.0, 70.0, 70.0],
        ]
    )
    frame_idx = torch.tensor([0, 0, 2, 1])
    crops, _ = extract_face_from_bbox_torch(
        frames, bboxes, face_size=8, frame_idx=frame_idx
    )
    assert crops.shape == (4, 3, 8, 8)
    # Crop 0 from frame 0 → all 1.0. Crop 2 from frame 2 → all 3.0. Crop 3 from frame 1 → all 2.0.
    assert torch.allclose(crops[0], torch.full_like(crops[0], 1.0))
    assert torch.allclose(crops[1], torch.full_like(crops[1], 1.0))
    assert torch.allclose(crops[2], torch.full_like(crops[2], 3.0))
    assert torch.allclose(crops[3], torch.full_like(crops[3], 2.0))


def test_extract_face_legacy_modulo_indexing_warned():
    """When frame_idx is None and B>1, the legacy `arange(N) % B` mapping kicks
    in. The mapping is only correct when N % B == 0 and the caller has
    interleaved faces in that exact order. Document the legacy behavior."""
    frames = _solid_color_frames()  # 3 frames
    bboxes = torch.tensor([[10.0, 10.0, 30.0, 30.0]] * 6)
    crops, _ = extract_face_from_bbox_torch(frames, bboxes, face_size=8)
    # arange(6) % 3 = [0, 1, 2, 0, 1, 2] → values 1, 2, 3, 1, 2, 3.
    expected = torch.tensor([1.0, 2.0, 3.0, 1.0, 2.0, 3.0])
    actual = crops.mean(dim=(1, 2, 3))
    assert torch.allclose(actual, expected)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_square_pad_off_frame_crop_matches_cpu_on_mps():
    image = torch.rand((1, 3, 120, 160), generator=torch.Generator().manual_seed(0))
    box = torch.tensor([[40.0, -30.0, 120.0, 60.0]])  # runs off the top of the frame
    frame_idx = torch.zeros(1, dtype=torch.long)

    def crop(device):
        faces, _ = extract_face_square_pad_torch(
            image.to(device),
            box.to(device),
            face_size=64,
            expand_bbox=1.2,
            frame_idx=frame_idx.to(device),
        )
        return faces.cpu()

    torch.testing.assert_close(crop("mps"), crop("cpu"), atol=1e-4, rtol=0)


# Many-faces memory (issue #384): the crop must not copy a frame per face.


def _crowd(n_faces=40, n_frames=3, h=120, w=160):
    g = torch.Generator().manual_seed(0)
    frames = torch.rand((n_frames, 3, h, w), generator=g)
    cx = torch.rand(n_faces, generator=g) * w
    cy = torch.rand(n_faces, generator=g) * h
    half = 5 + torch.rand(n_faces, generator=g) * 20  # some boxes run off-frame
    boxes = torch.stack([cx - half, cy - 1.2 * half, cx + half, cy + 1.2 * half], dim=1)
    frame_idx = torch.randint(0, n_frames, (n_faces,), generator=g)  # not sorted
    return frames, boxes, frame_idx


def _per_face_copy_grid_sample(monkeypatch):
    """Swap in the pre-#384 sampling (one full frame copied per face) as the
    reference the per-frame implementation has to reproduce exactly."""
    from feat.utils import image_operations

    def reference(frame, grid, face_indices, padding_mode):
        return F.grid_sample(
            frame[face_indices], grid, padding_mode=padding_mode, align_corners=False
        )

    monkeypatch.setattr(image_operations, "_grid_sample_per_frame", reference)


@pytest.mark.parametrize(
    "crop", [extract_face_from_bbox_torch, extract_face_square_pad_torch]
)
def test_crop_matches_per_face_copy_reference(crop, monkeypatch):
    frames, boxes, frame_idx = _crowd()
    faces, meta = crop(frames, boxes, face_size=32, frame_idx=frame_idx)
    _per_face_copy_grid_sample(monkeypatch)
    ref_faces, ref_meta = crop(frames, boxes, face_size=32, frame_idx=frame_idx)
    assert faces.shape == (40, 3, 32, 32)
    torch.testing.assert_close(faces, ref_faces, atol=1e-6, rtol=0)
    torch.testing.assert_close(meta, ref_meta)


@pytest.mark.parametrize(
    "crop", [extract_face_from_bbox_torch, extract_face_square_pad_torch]
)
def test_crop_never_duplicates_a_frame_per_face(crop, monkeypatch):
    """Each grid_sample call gets ONE frame, however many faces it holds; the
    sampled input therefore totals at most the batch itself, not N x frame."""
    from feat.utils import image_operations

    frames, boxes, frame_idx = _crowd(n_faces=200)
    sampled = []
    real = F.grid_sample

    def spy(inp, grid, **kwargs):
        sampled.append(tuple(inp.shape))
        return real(inp, grid, **kwargs)

    monkeypatch.setattr(image_operations.F, "grid_sample", spy)
    faces, _ = crop(frames, boxes, face_size=16, frame_idx=frame_idx)
    assert faces.shape[0] == 200
    assert all(shape[0] == 1 for shape in sampled)
    assert len(sampled) <= frames.shape[0]


@pytest.mark.parametrize(
    "crop", [extract_face_from_bbox_torch, extract_face_square_pad_torch]
)
def test_crop_with_no_faces_returns_empty(crop):
    frames, _, _ = _crowd()
    faces, _ = crop(
        frames,
        torch.empty((0, 4)),
        face_size=16,
        frame_idx=torch.empty((0,), dtype=torch.long),
    )
    assert faces.shape == (0, 3, 16, 16)


# ArcFace five-point alignment


def test_arcface_alignment_is_identity_when_points_sit_on_the_template():
    chip = torch.rand((2, 3, 112, 112), generator=torch.Generator().manual_seed(0))
    points = (torch.tensor(ARCFACE_TEMPLATE_112) + 0.5).expand(2, -1, -1)
    torch.testing.assert_close(
        align_faces_to_arcface_template(chip, points), chip, atol=1e-4, rtol=0
    )


def test_arcface_alignment_undoes_rotation_scale_and_shift():
    """Mark the five points in a rotated, scaled, shifted chip: after alignment
    each mark sits on its template position."""
    theta, scale, shift = 0.5, 1.8, torch.tensor([30.0, 45.0])
    rot = scale * torch.tensor(
        [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]],
        dtype=torch.float32,
    )
    template = torch.tensor(ARCFACE_TEMPLATE_112) + 0.5
    points = template @ rot.T + shift
    yy, xx = torch.meshgrid(
        torch.arange(256.0) + 0.5, torch.arange(256.0) + 0.5, indexing="ij"
    )
    chip = torch.zeros((1, 5, 256, 256))
    for i, (px, py) in enumerate(points):
        chip[0, i] = torch.exp(-((xx - px) ** 2 + (yy - py) ** 2) / (2 * 4.0**2))

    aligned = align_faces_to_arcface_template(chip, points[None])
    assert aligned.shape == (1, 5, 112, 112)
    for i, (tx, ty) in enumerate(template):
        peak = aligned[0, i].argmax()
        assert abs(float(peak % 112) + 0.5 - float(tx)) <= 1.0
        assert abs(float(peak // 112) + 0.5 - float(ty)) <= 1.0


def test_arcface_points_are_image_left_first_whatever_the_vertex_order():
    mesh = torch.zeros((2, 478, 2))
    for row, (eye_468, eye_473, m61, m291) in enumerate(
        [(70.0, 30.0, 35.0, 66.0), (30.0, 70.0, 66.0, 35.0)]  # second is mirrored
    ):
        mesh[row, 468, 0], mesh[row, 473, 0] = eye_468, eye_473
        mesh[row, 61, 0], mesh[row, 291, 0] = m61, m291
        mesh[row, 1] = torch.tensor([50.0, 60.0])
    points = arcface_points_from_mesh478(mesh)
    assert points.shape == (2, 5, 2)
    for row in range(2):
        assert points[row, :, 0].tolist() == [30.0, 70.0, 50.0, 35.0, 66.0]
