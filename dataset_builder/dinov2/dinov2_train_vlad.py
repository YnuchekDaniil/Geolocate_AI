from pathlib import Path
import argparse
import hashlib
import json
import time
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits
from .dinov2_build_index import load_dataset, DATASET_DIR

ROOT = DATASET_DIR / 'experiments' / 'dinov2_local_features'


def load_features(path, image_id):
    with np.load(path, allow_pickle=False) as data:
        if str(data['image_id'].item()) != image_id:
            raise ValueError(f'ID mismatch: {path}')
        x = data['features'].astype(np.float32)
        if tuple(data['patch_grid']) != (16, 16) or tuple(data['input_size']) != (224, 224):
            raise ValueError(f'Unexpected input layout: {path}')
    if x.shape != (256, 384) or not np.isfinite(x).all() or not np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-3):
        raise ValueError(f'Invalid descriptors: {path}')
    return x


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--clusters', type=int, choices=[16, 32, 64], default=32)
    args = parser.parse_args()
    start = time.perf_counter()
    train, val = load_dataset('train'), load_dataset('val')
    for field in ('image_id', 'sequence_id', 'grid_cell_1km', 'spatial_block'):
        shared = set(train[field].astype(str)) & set(val[field].astype(str))
        print(f'Shared {field}: {len(shared)}')
        if shared:
            raise ValueError(f'Leakage: {field}')
    ids = train['image_id'].astype(str).tolist()
    if not ids:
        raise ValueError('Empty Train')
    expected = {f'{i}.npz' for i in ids}
    actual = {p.name for p in (ROOT / 'train').glob('*.npz') if not p.name.endswith('.tmp.npz')}
    if expected != actual:
        raise ValueError(f'Train files mismatch: missing={len(expected-actual)}, extra={len(actual-expected)}')
    x = np.empty((len(ids)*256, 384), dtype=np.float32)
    for j, image_id in enumerate(ids):
        x[j*256:(j+1)*256] = load_features(ROOT / 'train' / f'{image_id}.npz', image_id)
        if (j+1)%100 == 0 or j+1 == len(ids):
            print(f'Loaded {j+1}/{len(ids)}')
    print('Training matrix:', x.shape)
    model = MiniBatchKMeans(n_clusters=args.clusters, batch_size=4096, max_iter=100, random_state=42, n_init=3, compute_labels=True)
    with threadpool_limits(limits=4):
        model.fit(x)
    centers = model.cluster_centers_.astype(np.float32)
    counts = np.bincount(model.labels_, minlength=args.clusters)
    if centers.shape != (args.clusters,384) or not np.isfinite(centers).all() or np.any(counts == 0):
        raise ValueError('Invalid or empty clusters')
    out = ROOT / 'vocabularies' / f'k{args.clusters}'
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'vocabulary.npz'
    tmp = out / 'vocabulary.tmp.npz'
    np.savez_compressed(tmp, centers=centers, train_image_ids=np.asarray(ids,dtype=str), cluster_counts=counts)
    tmp.replace(path)
    summary = dict(clusters=args.clusters, train_images=len(ids), descriptors=len(x), dimension=384, vlad_dimension=args.clusters*384, batch_size=4096, max_iter=100, random_state=42, n_init=3, inertia=float(model.inertia_), iterations=int(model.n_iter_), cluster_counts=counts.tolist(), vocabulary_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), elapsed_sec=time.perf_counter()-start)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('\nVLAD VOCABULARY SUMMARY')
    print(json.dumps(summary, indent=2))
    print('Output:', path)
    print('[SUCCESS] VLAD VOCABULARY TRAINED')

if __name__ == '__main__':
    main()
