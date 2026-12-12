import argparse
import hashlib
import json
import time
import numpy as np
from threadpoolctl import threadpool_limits
from .dinov2_build_index import load_dataset, DATASET_DIR, save_embeddings
from .dinov2_train_vlad import load_features

ROOT = DATASET_DIR / 'experiments' / 'dinov2_local_features'


def aggregate_vlad(x, centers):
    distances = (x*x).sum(1)[:, None] + (centers*centers).sum(1)[None, :] - 2*(x @ centers.T)
    labels = distances.argmin(axis=1)
    residuals = np.zeros_like(centers)
    np.add.at(residuals, labels, x - centers[labels])
    norms = np.linalg.norm(residuals, axis=1, keepdims=True)
    residuals /= np.maximum(norms, 1e-12)
    vector = residuals.ravel()
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError('Degenerate VLAD vector')
    return (vector / norm).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--clusters', type=int, choices=[16,32,64], default=32)
    args = parser.parse_args()
    start = time.perf_counter()
    train, val = load_dataset('train'), load_dataset('val')
    for field in ('image_id','sequence_id','grid_cell_1km','spatial_block'):
        shared = set(train[field].astype(str)) & set(val[field].astype(str))
        print(f'Shared {field}: {len(shared)}')
        if shared:
            raise ValueError(f'Leakage: {field}')
    vocab = ROOT / 'vocabularies' / f'k{args.clusters}' / 'vocabulary.npz'
    digest = hashlib.sha256(vocab.read_bytes()).hexdigest()
    summary = json.loads(vocab.with_name('summary.json').read_text(encoding='utf-8'))
    if digest != summary['vocabulary_sha256']:
        raise ValueError('Vocabulary checksum mismatch')
    with np.load(vocab, allow_pickle=False) as data:
        centers = data['centers'].astype(np.float32)
        fitted_ids = data['train_image_ids'].astype(str).tolist()
    if sorted(fitted_ids) != sorted(train.image_id.astype(str).tolist()):
        raise ValueError('Vocabulary training IDs mismatch')
    if centers.shape != (args.clusters,384) or not np.isfinite(centers).all():
        raise ValueError('Invalid centers')
    out = DATASET_DIR / 'experiments' / f'dinov2_vlad_k{args.clusters}'
    results = {}
    with threadpool_limits(limits=4):
        for split, df in [('train',train),('val',val)]:
            ids = df.image_id.astype(str).tolist()
            expected = {f'{i}.npz' for i in ids}
            actual = {p.name for p in (ROOT / split).glob('*.npz') if not p.name.endswith('.tmp.npz')}
            if expected != actual or not ids:
                raise ValueError(f'{split}: feature file mismatch')
            records = {}
            for j, (_, row) in enumerate(df.iterrows(),1):
                image_id = str(row.image_id)
                x = load_features(ROOT / split / f'{image_id}.npz', image_id)
                vector = aggregate_vlad(x, centers)
                if vector.shape != (args.clusters*384,) or not np.isfinite(vector).all() or not np.isclose(np.linalg.norm(vector),1,atol=1e-5):
                    raise ValueError(f'Invalid VLAD: {image_id}')
                records[image_id] = dict(image_id=image_id, sequence_id=str(row.sequence_id), city=str(row.city), latitude=float(row.latitude), longitude=float(row.longitude), grid_cell_1km=str(row.grid_cell_1km), spatial_block=str(row.spatial_block), embedding=vector)
                if j%100 == 0 or j == len(df):
                    print(f'{split}: {j}/{len(df)}')
            path = out / f'{split}_flat_embeddings.npz'
            save_embeddings(records, ids, path)
            with np.load(path, allow_pickle=False) as data:
                vectors = data['embeddings']
                norms = np.linalg.norm(vectors,axis=1)
                if vectors.shape != (len(ids),args.clusters*384) or not np.allclose(norms,1,atol=1e-5) or data['image_ids'].astype(str).tolist() != ids:
                    raise ValueError('Saved index verification failed')
                results[split] = dict(images=len(ids), shape=list(vectors.shape), norm_min=float(norms.min()), norm_max=float(norms.max()), file_bytes=path.stat().st_size)
    report = dict(clusters=args.clusters, vocabulary_sha256=digest, assignment='euclidean_hard', normalization='intra_then_l2', splits=results, elapsed_sec=time.perf_counter()-start)
    (out / 'index_summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('\nVLAD INDEX SUMMARY\n'+json.dumps(report,indent=2))
    print('Output:',out)
    print('[SUCCESS] VLAD INDEX BUILD COMPLETED')

if __name__ == '__main__':
    main()
