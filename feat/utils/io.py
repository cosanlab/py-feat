"""
Feat utility and helper functions for inputting and outputting data.
"""

import os
import contextlib
import pandas as pd
import feat
from feat.utils import (
    MP_BLENDSHAPE_NAMES,
    FEAT_EMOTION_COLUMNS,
    FEAT_GAZE_COLUMNS,
    FEAT_FACEBOX_COLUMNS,
    FEAT_TIME_COLUMNS,
    OPENFACE_ORIG_COLUMNS,
    openface_AU_columns,
    openface_2d_landmark_columns,
    openface_facepose_columns,
    openface_gaze_columns,
    openface_time_columns,
    FEAT_FACEPOSE_COLUMNS_6D,
    FEAT_IDENTITY_COLUMNS,
)


from torchvision.datasets.utils import download_url as tv_download_url
from torchvision.io import read_image
from torchvision.transforms.functional import to_pil_image
import warnings
from torchcodec.decoders import VideoDecoder

__all__ = [
    "get_resource_path",
    "get_test_data_path",
    "validate_input",
    "download_url",
    "read_openface",
    "load_pil_img",
    "decode_video",
    "video_to_tensor",
]


def get_resource_path():
    """Get path to feat resource directory."""
    return os.path.join(feat.__path__[0], "resources")


def get_test_data_path():
    """Get path to feat test data directory."""
    return os.path.join(feat.__path__[0], "tests", "data")


def validate_input(inputFname):
    """
    Given a string filename or list containing string files names, ensures that the
    file(s) exist. Always returns a non-nested list, potentionally containing a single element.

    Args:
        inputFname (str or list): file name(s)

    Raises:
        FileNotFoundError: if any file name(s) don't exist

    Returns:
        list: list of file names (even if input was a str)
    """

    assert isinstance(
        inputFname, (str, list)
    ), "inputFname must be a string path to image or list of image paths"

    if isinstance(inputFname, str):
        inputFname = [inputFname]

    for inputF in inputFname:
        if not os.path.exists(inputF):
            raise FileNotFoundError(f"File {inputF} not found.")
    return inputFname


def download_url(*args, **kwargs):
    """By default just call download_url from torch vision, but we pass a verbose =
    False keyword argument, then call download_url with a special context manager than
    suppresses the print messages"""
    verbose = kwargs.pop("verbose", True)

    if verbose:
        return tv_download_url(*args, **kwargs)

    with open(os.devnull, "w") as f, contextlib.redirect_stdout(f):
        return tv_download_url(*args, **kwargs)


def read_feat(fexfile):
    """Read a Parquet or CSV file saved from a Py-Feat detector back into a ``Fex``.

    A Parquet file written by ``detect(save=...)`` or ``Fex.write`` carries its
    own column-group metadata, and is read a block at a time, so a file larger
    than memory comes back as a file-backed Fex. For CSV (and Parquet files
    from elsewhere) the metadata is inferred: auto-detects whether the file came from ``Detectorv1`` or ``Detectorv2`` and
    restores the matching column-group metadata so the ``.aus`` / ``.emotions`` /
    ``.poses`` / ``.gaze`` accessors work. ``Detectorv2`` is identified by its
    valence/arousal + 478-vertex mesh columns, which ``Detectorv1`` never emits;
    its emotion columns are also capitalized (``Happy``/``Neutral``/...) rather
    than the lowercase v1 set.

    Args:
        fexfile: Path to a facial-expression Parquet or CSV file.

    Returns:
        Fex of processed facial expressions
    """
    from feat.multitask import EMOTION_COLUMNS_V2

    from feat.utils.storage import PARQUET_SUFFIXES, read_parquet_frame

    suffix = os.path.splitext(str(fexfile))[1].lower()
    if suffix in PARQUET_SUFFIXES:
        d, metadata = read_parquet_frame(fexfile)
        if metadata:
            return feat.Fex(d, filename=fexfile, **metadata)
    else:
        d = pd.read_csv(fexfile, sep="\t" if suffix == ".tsv" else ",")
    # Iterating an Arrow-backed column index (pandas 3) is slow; do it once.
    names = d.columns.tolist()
    au_columns = [col for col in names if "AU" in col]
    blendshape_columns = [col for col in MP_BLENDSHAPE_NAMES if col in d.columns] or None
    gaze_columns = [col for col in FEAT_GAZE_COLUMNS if col in d.columns] or None

    is_v2 = {"valence", "arousal"}.issubset(names) or any(
        col.startswith("mesh_x_") for col in names
    )
    if is_v2:
        return feat.Fex(
            d,
            filename=fexfile,
            au_columns=au_columns,
            emotion_columns=[c for c in EMOTION_COLUMNS_V2 if c in d.columns],
            facebox_columns=FEAT_FACEBOX_COLUMNS,
            landmark_columns=openface_2d_landmark_columns,
            facepose_columns=FEAT_FACEPOSE_COLUMNS_6D,
            gaze_columns=gaze_columns,
            identity_columns=[c for c in FEAT_IDENTITY_COLUMNS[1:] if c in d.columns]
            or None,
            blendshape_columns=blendshape_columns,
            detector="Detectorv2",
            time_columns=FEAT_TIME_COLUMNS,
        )

    fex = feat.Fex(
        d,
        filename=fexfile,
        au_columns=au_columns,
        emotion_columns=FEAT_EMOTION_COLUMNS,
        facebox_columns=FEAT_FACEBOX_COLUMNS,
        landmark_columns=openface_2d_landmark_columns,
        facepose_columns=FEAT_FACEPOSE_COLUMNS_6D,
        identity_columns=FEAT_IDENTITY_COLUMNS[1:],
        blendshape_columns=blendshape_columns,
        detector="Feat",
        time_columns=FEAT_TIME_COLUMNS,
    )
    return fex


def read_openface(openfacefile, features=None):
    """
    This function reads in an OpenFace exported facial expression file.
    Args:
        features: If a list of column names are passed, those are returned. Otherwise, default returns the following features:
        ['frame', 'timestamp', 'confidence', 'success', 'gaze_0_x',
       'gaze_0_y', 'gaze_0_z', 'gaze_1_x', 'gaze_1_y', 'gaze_1_z',
       'pose_Tx', 'pose_Ty', 'pose_Tz', 'pose_Rx', 'pose_Ry', 'pose_Rz',
       'x_0', 'x_1', 'x_2', 'x_3', 'x_4', 'x_5', 'x_6', 'x_7', 'x_8',
       'x_9', 'x_10', 'x_11', 'x_12', 'x_13', 'x_14', 'x_15', 'x_16',
       'x_17', 'x_18', 'x_19', 'x_20', 'x_21', 'x_22', 'x_23', 'x_24',
       'x_25', 'x_26', 'x_27', 'x_28', 'x_29', 'x_30', 'x_31', 'x_32',
       'x_33', 'x_34', 'x_35', 'x_36', 'x_37', 'x_38', 'x_39', 'x_40',
       'x_41', 'x_42', 'x_43', 'x_44', 'x_45', 'x_46', 'x_47', 'x_48',
       'x_49', 'x_50', 'x_51', 'x_52', 'x_53', 'x_54', 'x_55', 'x_56',
       'x_57', 'x_58', 'x_59', 'x_60', 'x_61', 'x_62', 'x_63', 'x_64',
       'x_65', 'x_66', 'x_67', 'y_0', 'y_1', 'y_2', 'y_3', 'y_4', 'y_5',
       'y_6', 'y_7', 'y_8', 'y_9', 'y_10', 'y_11', 'y_12', 'y_13', 'y_14',
       'y_15', 'y_16', 'y_17', 'y_18', 'y_19', 'y_20', 'y_21', 'y_22',
       'y_23', 'y_24', 'y_25', 'y_26', 'y_27', 'y_28', 'y_29', 'y_30',
       'y_31', 'y_32', 'y_33', 'y_34', 'y_35', 'y_36', 'y_37', 'y_38',
       'y_39', 'y_40', 'y_41', 'y_42', 'y_43', 'y_44', 'y_45', 'y_46',
       'y_47', 'y_48', 'y_49', 'y_50', 'y_51', 'y_52', 'y_53', 'y_54',
       'y_55', 'y_56', 'y_57', 'y_58', 'y_59', 'y_60', 'y_61', 'y_62',
       'y_63', 'y_64', 'y_65', 'y_66', 'y_67', 'X_0', 'X_1', 'X_2', 'X_3',
       'X_4', 'X_5', 'X_6', 'X_7', 'X_8', 'X_9', 'X_10', 'X_11', 'X_12',
       'X_13', 'X_14', 'X_15', 'X_16', 'X_17', 'X_18', 'X_19', 'X_20',
       'X_21', 'X_22', 'X_23', 'X_24', 'X_25', 'X_26', 'X_27', 'X_28',
       'X_29', 'X_30', 'X_31', 'X_32', 'X_33', 'X_34', 'X_35', 'X_36',
       'X_37', 'X_38', 'X_39', 'X_40', 'X_41', 'X_42', 'X_43', 'X_44',
       'X_45', 'X_46', 'X_47', 'X_48', 'X_49', 'X_50', 'X_51', 'X_52',
       'X_53', 'X_54', 'X_55', 'X_56', 'X_57', 'X_58', 'X_59', 'X_60',
       'X_61', 'X_62', 'X_63', 'X_64', 'X_65', 'X_66', 'X_67', 'Y_0',
       'Y_1', 'Y_2', 'Y_3', 'Y_4', 'Y_5', 'Y_6', 'Y_7', 'Y_8', 'Y_9',
       'Y_10', 'Y_11', 'Y_12', 'Y_13', 'Y_14', 'Y_15', 'Y_16', 'Y_17',
       'Y_18', 'Y_19', 'Y_20', 'Y_21', 'Y_22', 'Y_23', 'Y_24', 'Y_25',
       'Y_26', 'Y_27', 'Y_28', 'Y_29', 'Y_30', 'Y_31', 'Y_32', 'Y_33',
       'Y_34', 'Y_35', 'Y_36', 'Y_37', 'Y_38', 'Y_39', 'Y_40', 'Y_41',
       'Y_42', 'Y_43', 'Y_44', 'Y_45', 'Y_46', 'Y_47', 'Y_48', 'Y_49',
       'Y_50', 'Y_51', 'Y_52', 'Y_53', 'Y_54', 'Y_55', 'Y_56', 'Y_57',
       'Y_58', 'Y_59', 'Y_60', 'Y_61', 'Y_62', 'Y_63', 'Y_64', 'Y_65',
       'Y_66', 'Y_67', 'Z_0', 'Z_1', 'Z_2', 'Z_3', 'Z_4', 'Z_5', 'Z_6',
       'Z_7', 'Z_8', 'Z_9', 'Z_10', 'Z_11', 'Z_12', 'Z_13', 'Z_14', 'Z_15',
       'Z_16', 'Z_17', 'Z_18', 'Z_19', 'Z_20', 'Z_21', 'Z_22', 'Z_23',
       'Z_24', 'Z_25', 'Z_26', 'Z_27', 'Z_28', 'Z_29', 'Z_30', 'Z_31',
       'Z_32', 'Z_33', 'Z_34', 'Z_35', 'Z_36', 'Z_37', 'Z_38', 'Z_39',
       'Z_40', 'Z_41', 'Z_42', 'Z_43', 'Z_44', 'Z_45', 'Z_46', 'Z_47',
       'Z_48', 'Z_49', 'Z_50', 'Z_51', 'Z_52', 'Z_53', 'Z_54', 'Z_55',
       'Z_56', 'Z_57', 'Z_58', 'Z_59', 'Z_60', 'Z_61', 'Z_62', 'Z_63',
       'Z_64', 'Z_65', 'Z_66', 'Z_67', 'p_scale', 'p_rx', 'p_ry', 'p_rz',
       'p_tx', 'p_ty', 'p_0', 'p_1', 'p_2', 'p_3', 'p_4', 'p_5', 'p_6',
       'p_7', 'p_8', 'p_9', 'p_10', 'p_11', 'p_12', 'p_13', 'p_14', 'p_15',
       'p_16', 'p_17', 'p_18', 'p_19', 'p_20', 'p_21', 'p_22', 'p_23',
       'p_24', 'p_25', 'p_26', 'p_27', 'p_28', 'p_29', 'p_30', 'p_31',
       'p_32', 'p_33', 'AU01_r', 'AU02_r', 'AU04_r', 'AU05_r', 'AU06_r',
       'AU07_r', 'AU09_r', 'AU10_r', 'AU12_r', 'AU14_r', 'AU15_r',
       'AU17_r', 'AU20_r', 'AU23_r', 'AU25_r', 'AU26_r', 'AU45_r',
       'AU01_c', 'AU02_c', 'AU04_c', 'AU05_c', 'AU06_c', 'AU07_c',
       'AU09_c', 'AU10_c', 'AU12_c', 'AU14_c', 'AU15_c', 'AU17_c',
       'AU20_c', 'AU23_c', 'AU25_c', 'AU26_c', 'AU28_c', 'AU45_c']

    Returns:
        dataframe of processed facial expressions

    """
    d = pd.read_csv(openfacefile, sep=",")
    d.columns = d.columns.str.strip(" ")
    # Check if features argument is passed and return only those features, else return basic emotion/AU features
    if isinstance(features, list):
        try:
            d = d[features]
        except Exception:
            raise KeyError([features, "not in openfacefile"])
    elif isinstance(features, type(None)):
        features = OPENFACE_ORIG_COLUMNS
        try:
            d = d[features]
        except Exception:
            pass
    fex = feat.Fex(
        d,
        filename=openfacefile,
        au_columns=openface_AU_columns,
        emotion_columns=None,
        facebox_columns=None,
        landmark_columns=openface_2d_landmark_columns,
        facepose_columns=openface_facepose_columns,
        gaze_columns=openface_gaze_columns,
        time_columns=openface_time_columns,
        detector="OpenFace",
    )
    fex["input"] = openfacefile
    return fex


_MPS_VIDEO_DECODE_WARNED = False


def decode_video(file_name):
    """Open a video for sliced or streamed decoding via torchcodec.

    Returns a `torchcodec.decoders.VideoDecoder`, which supports:
      - random access by integer index: `decoder[i]` -> [C, H, W] uint8 tensor
      - slicing: `decoder[a:b]` -> [N, C, H, W] uint8 tensor
      - iteration: `for frame in decoder: ...` streams without loading the
        whole video into memory
      - metadata: `decoder.metadata` (frame count, fps, dimensions, codec)

    Decoding is on CPU on macOS (Apple Silicon) and Linux without an NVIDIA
    GPU; CUDA NVDEC is used automatically when available. There is no MPS
    hardware-decode path in torchcodec today; transfer decoded tensors to
    MPS via `.to('mps')` for inference. The warning is emitted once per
    process the first time `decode_video` is called on a system with MPS
    available, so users on Apple Silicon understand that the decode itself
    is happening on the CPU.
    """
    global _MPS_VIDEO_DECODE_WARNED
    if not _MPS_VIDEO_DECODE_WARNED:
        try:
            import torch as _torch

            mps_available = (
                hasattr(_torch.backends, "mps") and _torch.backends.mps.is_available()
            )
        except Exception:
            mps_available = False
        if mps_available:
            warnings.warn(
                "decode_video: torchcodec does not support MPS hardware video "
                "decoding. Decoding will run on CPU; transfer decoded tensors "
                "to MPS via `.to('mps')` for inference.",
                stacklevel=2,
            )
        _MPS_VIDEO_DECODE_WARNED = True
    return VideoDecoder(file_name)


def video_to_tensor(file_name):
    """Decode an entire video to a [T, C, H, W] uint8 tensor.

    Convenience wrapper around `decode_video`. Loads the whole video into
    memory; only suitable for short clips. For long videos prefer
    `decode_video(file_name)` and slice or iterate.
    """
    return decode_video(file_name)[:]


def load_pil_img(file_name, frame_id):
    """Helper function to load a PIL image from a picture or video.

    For video inputs only the requested frame is decoded - prior versions
    decoded the entire video and indexed in, which was wasteful for long
    videos.

    Args:
        file_name (str): path to file. Can be image or video.
        frame_id (int): if video, the frame index to load.

    Returns:
        image: PIL Image instance.
    """

    file_extension = os.path.basename(file_name).split(".")[-1]
    if file_extension.lower() in ["jpg", "jpeg", "png", "bmp", "tiff", "pdf"]:
        frame_img = read_image(file_name)
    else:
        frame_img = decode_video(file_name)[int(frame_id)]
    return to_pil_image(frame_img)
