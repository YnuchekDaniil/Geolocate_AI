from pathlib import Path
import argparse
import time
import shutil
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from .dinov2_build_index import load_dataset, load_model, DEVICE, DATASET_DIR, EXPECTED_DIMENSION

OUTPUT_DIR = DATASET_DIR / 'experiments' / 'dinov2_local_features' / 'pilot'

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=['train', 'val'], default='train')
    parser.add_argument('--limit', type=int, default=None)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    torch.set_num_threads(4)
    print('GELOCATE AI — DINOV2 LOCAL FEATURES BUILD')
    df = load_dataset(args.split)
    if args.limit is not None:
        df = df.head(args.limit)
    output_dir = OUTPUT_DIR.parent / args.split
    if df.empty:
        raise ValueError('Empty training sample')
    model, processor = load_model()
    patch = model.config.patch_size
    ph, pw = (patch, patch) if isinstance(patch, int) else patch
    output_dir.mkdir(parents=True, exist_ok=True)
    times, sizes, counts = [], [], []
    for i, (_, row) in enumerate(df.iterrows(), 1):
        image_id = str(row['image_id'])
        path = output_dir / f'{image_id}.npz'
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                f = data['features']
                if str(data['image_id'].item()) != image_id or f.shape != (256, 384) or not np.isfinite(f).all() or not np.allclose(np.linalg.norm(f, axis=1), 1, atol=1e-3):
                    raise ValueError(f'Invalid checkpoint: {path}')
            print(f'[{i}/{len(df)}] Existing: {image_id}')
            continue
        start = time.perf_counter()
        with Image.open(Path(str(row['local_path']))) as source:
            image = source.convert('RGB')
        original_size = image.size
        inputs = processor(images=image, return_tensors='pt')
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
        h, w = inputs['pixel_values'].shape[-2:]
        if h % ph or w % pw:
            raise ValueError('Input size is not divisible by patch size')
        expected = (h // ph) * (w // pw)
        with torch.inference_mode():
            hidden = model(**inputs).last_hidden_state
            # Standard DINOv2 Small: one CLS token, followed by patch tokens.
            if tuple(hidden.shape) != (1, expected + 1, EXPECTED_DIMENSION):
                raise ValueError(f'Unexpected token layout: {tuple(hidden.shape)}')
            raw = hidden[0, 1:, :].float()
            if not torch.isfinite(raw).all() or (raw.norm(dim=-1) < 1e-12).any():
                raise ValueError('Invalid local descriptors')
            features = F.normalize(raw, p=2, dim=-1).cpu().numpy()
        elapsed = time.perf_counter() - start
        norms = np.linalg.norm(features, axis=1)
        if not np.allclose(norms, 1, atol=1e-3):
            raise ValueError('Invalid descriptor norms')
        image_id = str(row['image_id'])
        path = output_dir / f'{image_id}.npz'
        np.savez_compressed(path.with_suffix(".tmp.npz"), image_id=np.array(image_id), features=features,
                            patch_grid=np.array([h // ph, w // pw]),
                            input_size=np.array([h, w]))
        path.with_suffix(".tmp.npz").replace(path)
        times.append(elapsed)
        sizes.append(path.stat().st_size)
        counts.append(features.nbytes)
        print(f'[{i}/{len(df)}] {row["city"]} | {image_id}')
        print(f'  Original W x H: {original_size} | Input H x W: {h} x {w}')
        print(f'  Patch grid: {h//ph} x {w//pw} | Hidden shape: {tuple(hidden.shape)}')
        print(f'  Local features: {features.shape} | Norm range: {norms.min():.6f}–{norms.max():.6f}')
        print(f'  Extraction: {elapsed:.3f} sec | Raw: {features.nbytes/1024:.1f} KiB | NPZ: {sizes[-1]/1024:.1f} KiB')
    print('\nLOCAL FEATURES SUMMARY')
    print('Successful:', len(df), '/', len(df))
    print('Newly extracted:', len(times))
    if not times:
        print('[SUCCESS] All requested files already exist')
        return
    print(f'Mean extraction time: {np.mean(times):.3f} sec')
    print(f'Pilot descriptor bytes: {sum(counts)/1024**2:.2f} MiB')
    print(f'Pilot NPZ bytes: {sum(sizes)/1024**2:.2f} MiB')
    for n in (927, 1221):
        print(f'Estimated raw storage for {n} images: {np.mean(counts)*n/1024**2:.2f} MiB')
    print(f'Free disk: {shutil.disk_usage(output_dir).free/1024**3:.2f} GiB')
    print('Output:', output_dir)
    print('[SUCCESS] LOCAL FEATURES BUILD COMPLETED')

if __name__ == '__main__':
    main()
