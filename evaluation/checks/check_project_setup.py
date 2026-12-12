"""Verify that the current machine has the assets for an offline demonstration."""
import argparse
from importlib.util import find_spec
import json
import sys
from pathlib import Path

from dataset_builder._paths import PROJECT_ROOT as ROOT
PACKAGES = ("streamlit", "streamlit_folium", "folium", "PIL", "torch", "torchvision", "transformers",
            "huggingface_hub", "cv2", "numpy", "scipy", "pandas", "sklearn")


def files(paths):
    missing = [str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
               for path in paths if not path.is_file() or path.stat().st_size == 0]
    return {"ok": not missing, "missing": missing}


def cached_model(name, *, safetensors_only=False):
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        cache = Path(snapshot_download(name, local_files_only=True))
    except LocalEntryNotFoundError:
        return dict(ok=False, model=name, missing=["Snapshot is absent from the local Hugging Face cache"])
    check = files([cache / "config.json", cache / "preprocessor_config.json"])
    weights = [cache / "model.safetensors"]
    if not safetensors_only:
        weights.append(cache / "pytorch_model.bin")
    if not any(path.is_file() and path.stat().st_size > 0 for path in weights):
        check["missing"].append("Model weights")
    check.update(ok=not check["missing"], model=name, snapshot=str(cache))
    return check


def salad_files(fusion):
    import numpy as np

    from models.belarus_salad import SIZE, WORK
    from models.belarus_salad_refinement import CONFIG, cache_directory
    from models.belarus_reranker import file_digest

    cache = cache_directory()
    checkpoint = cache / "dino_salad.ckpt"
    adaptation = WORK / "adaptation.npz"
    check = files([fusion, checkpoint, adaptation, CONFIG])
    check["cache"] = str(cache)
    if not check["ok"]:
        return check
    with np.load(fusion, allow_pickle=False) as saved, np.load(adaptation, allow_pickle=False) as adapted:
        ids = saved["ids"]
        signature = f"{file_digest(checkpoint)}:{file_digest(ROOT / 'models/belarus_salad.py')}:{SIZE}"
        if not np.array_equal(adapted["ids"], ids) or adapted["signature"].item() != signature:
            check["missing"].append("Incompatible SALAD gallery IDs or weights")
    batch_size = 128
    starts = range(0, len(ids), batch_size)
    for start in starts:
        path = cache / "gallery" / f"batch_{start:05}.npz"
        try:
            with np.load(path, allow_pickle=False) as batch:
                if batch["signature"].item() != signature or not np.array_equal(batch["ids"], ids[start:start + batch_size]):
                    check["missing"].append(f"Incompatible SALAD batch: {path.name}")
        except (OSError, KeyError, ValueError):
            check["missing"].append(f"Missing or unreadable SALAD batch: {path.name}")
    check.update(ok=not check["missing"], batches=len(starts), references=len(ids))
    return check


def check():
    missing = [name for name in PACKAGES if find_spec(name) is None]
    required = dict(packages={"ok": not missing, "missing": missing},
                    interface=files([ROOT / "app.py", ROOT / "ui.css", ROOT / "data/worldcities.csv"]))
    extras = {}
    if not missing:
        from dataset_builder.dinov2_build_index import MODEL_NAME as DINO
        from dataset_builder.dinov2_vlad_retrieval import TRAIN_PATH
        from dataset_builder.streetclip_build_index import MODEL_NAME as STREET
        from models.belarus_alternative_areas import RELEASE as AREAS
        from models.belarus_sequence_search import RELEASE as SEQUENCE
        from models.belarus_v2 import RELEASE as BELARUS
        from models.coverage_25 import RELEASE as COVERAGE
        from models.dense_belarus import RELEASE as DENSE
        from models.eigenplaces_belarus import WEIGHTS
        from models.finetuned_retrieval import RELEASE as TRAINED
        from models.fused_belarus_geolocator import RELEASE as FUSION, REPEAT_GALLERY, STREET_GALLERY
        from models.geolocator import VOCABULARY
        from models.local_words import WORD_INDEX
        from models.streetclip_alternatives import RELEASE as GLOBAL_ALTERNATIVES
        from models.streetclip_country_ranking import RELEASE as COUNTRY_RANKING
        from models.streetclip_regions import RELEASE as REGIONS
        from models.streetclip_support import RELEASE as WARNINGS
        from utils import DATASET, STREETCLIP_INDEX

        required["StreetCLIP"] = cached_model(STREET)
        required["DINOv2"] = cached_model(DINO, safetensors_only=True)
        fallback = files([TRAIN_PATH, TRAIN_PATH.parent / "index_summary.json",
                          TRAIN_PATH.parent / "sequence_retrieval/sequence_summary.json"])
        dense_basic = files([BELARUS, DENSE])
        vocabulary = files([VOCABULARY])
        required["local_base"] = {"ok": vocabulary["ok"] and (fallback["ok"] or dense_basic["ok"]),
                                  "vocabulary": vocabulary, "dense": dense_basic, "fallback": fallback}
        extras["local_fusion"] = files([BELARUS, DENSE, TRAINED, WORD_INDEX, FUSION, WEIGHTS,
                                       REPEAT_GALLERY, STREET_GALLERY])
        extras["SALAD"] = salad_files(FUSION)
        extras["local_refinements"] = files([COVERAGE, AREAS, SEQUENCE])
        extras["global_references"] = files([STREETCLIP_INDEX, DATASET / "global_street_references_v1/release.npz"])
        extras["global_refinements"] = files([COUNTRY_RANKING, GLOBAL_ALTERNATIVES, REGIONS, WARNINGS])
    ready = all(item["ok"] for item in required.values())
    return dict(python=sys.version.split()[0], environment=sys.executable, base_ready=ready,
                full_demo_ready=ready and bool(extras) and all(item["ok"] for item in extras.values()),
                required=required, optional=extras)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, help="Save a copy of the report")
    args = parser.parse_args()
    report = check()
    content = json.dumps(report, indent=2, ensure_ascii=False)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(content + "\n", encoding="utf-8")
    print(content)
    return 0 if report["full_demo_ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
