"""Use the installed OpenVINO GPU for fixed-size LightGlue descriptor matching."""
import sys
from pathlib import Path

import numpy as np
import torch

from evaluation.openvino_coverage import RUNTIME
from models.belarus_lightglue import SIZE

PAIRS = 7
KEYPOINTS = 256


class FixedPairs(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, points, descriptors, mask):
        return self.model._match_image_pair(points, descriptors, SIZE[1], SIZE[0], mask=mask)[:2]


def accelerator(model, folder):
    sys.path.insert(0, str(RUNTIME))
    import openvino as ov

    core = ov.Core()
    if "GPU" not in core.available_devices:
        raise RuntimeError("OpenVINO GPU unavailable")
    model.depth_confidence = model.width_confidence = -1
    wrapper = FixedPairs(model).eval()
    random = torch.Generator().manual_seed(416)
    test = (torch.rand((PAIRS, 2, KEYPOINTS, 2), generator=random) * torch.tensor(SIZE),
            torch.rand((PAIRS, 2, KEYPOINTS, 256), generator=random),
            torch.ones((PAIRS, 2, KEYPOINTS), dtype=torch.bool))
    test[1][:, 1] = test[1][:, 0]
    with torch.inference_mode():
        expected = wrapper(*test)
        path = Path(folder) / "fixed_lightglue.xml"
        if not path.is_file():
            representation = ov.convert_model(wrapper, example_input=test)
            ov.save_model(representation, path, compress_to_fp16=False)
        compiled = core.compile_model(str(path), "GPU", {"INFERENCE_PRECISION_HINT": "f32"})
    got = list(compiled(tuple(x.numpy() for x in test)).values())
    agreement = np.mean(expected[0].numpy() == got[0])
    if agreement < .995 or np.max(np.abs(expected[1].numpy() - got[1])) > .025:
        raise ValueError(f"OpenVINO LightGlue differs from PyTorch: {agreement:.4f} index agreement")
    print(f"LightGlue GPU validated: {agreement:.4f} index agreement", flush=True)

    def run(points, vectors, mask):
        count, _, width = mask.shape
        edge = ((0, PAIRS - count), (0, 0), (0, KEYPOINTS - width))
        arrays = (np.pad(points.numpy(), edge + ((0, 0),)), np.pad(vectors.numpy(), edge + ((0, 0),)),
                  np.pad(mask.numpy(), edge))
        return tuple(torch.from_numpy(x.reshape(PAIRS, 2, KEYPOINTS)[:count, :, :width].copy())
                     for x in compiled(arrays).values())

    return run
