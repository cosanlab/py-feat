"""Convert py-feat's pre-PyTorch-1.6 checkpoints on HuggingFace to safetensors.

Five model files were still in PyTorch's legacy (non-zipfile) pickle format.
PyTorch 2.16 refuses to read that format with ``weights_only=True`` because the
legacy loader is not safe on untrusted files, so those models stopped loading.
safetensors holds tensors only (no pickle at all), like the other py-feat
weights.

For each file this downloads the legacy checkpoint from its ``py-feat/<repo>``,
loads it, pulls out the state dict exactly as the loading code used to, writes
``<name>.safetensors`` and checks it reads back identical. Needs torch < 2.16
to read the originals.

Usage:
    python scripts/convert_legacy_checkpoints_to_safetensors.py --output converted/
    # then, per file printed at the end:
    huggingface-cli upload py-feat/<repo> converted/<name>.safetensors <name>.safetensors
"""

import argparse
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file

# (repo, legacy file, key holding the state dict or None, strip "module." prefix)
CHECKPOINTS = [
    ("mobilefacenet", "mobilefacenet_model_best.pth.tar", "state_dict", False),
    ("mobilenet", "mobilenet_224_model_best_gdconv_external.pth.tar", "state_dict", True),
    ("pfld", "pfld_model_best.pth.tar", "state_dict", False),
    ("resmasknet", "ResMaskNet_Z_resmasking_dropout1_rot30.pth", "net", False),
    ("facenet", "facenet_20180402_114759_vggface2.pth", None, False),
]


def safetensors_name(legacy_name):
    for suffix in (".pth.tar", ".pth"):
        if legacy_name.endswith(suffix):
            return legacy_name[: -len(suffix)] + ".safetensors"
    raise ValueError(legacy_name)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    for repo, legacy_name, key, strip_module in CHECKPOINTS:
        path = hf_hub_download(repo_id=f"py-feat/{repo}", filename=legacy_name)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        state = checkpoint if key is None else checkpoint[key]
        if strip_module:
            state = {k.replace("module.", ""): v for k, v in state.items()}
        # Some checkpoints alias one tensor under two names (the mobilenet one
        # does); safetensors stores each name's own copy.
        state = {k: v.clone().contiguous() for k, v in state.items()}

        out = args.output / safetensors_name(legacy_name)
        save_file(state, str(out), metadata={"source": f"py-feat/{repo}/{legacy_name}"})
        back = load_file(str(out))
        assert back.keys() == state.keys()
        assert all(
            back[k].dtype == v.dtype and torch.equal(back[k], v) for k, v in state.items()
        )
        print(
            f"{repo}: {len(state)} tensors, {out.stat().st_size / 2**20:.1f} MB\n"
            f"  huggingface-cli upload py-feat/{repo} {out} {out.name}"
        )


if __name__ == "__main__":
    main()
