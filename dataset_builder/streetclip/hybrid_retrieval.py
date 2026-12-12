"""Validation-only hybrid retrieval. Run as dataset_builder.hybrid_retrieval."""
import json
import numpy as np
import pandas as pd
from .streetclip_sequence_retrieval import (
    check_leakage, unique_sequence_ranking, predict_city,
    predict_coordinates, haversine_m, calculate_metrics,
)
from dataset_builder._paths import PROJECT_ROOT

ROOT = PROJECT_ROOT / 'data/dataset/experiments'
OUT = ROOT / 'hybrid_retrieval'
FIELDS = ('image_ids','sequence_ids','cities','latitudes','longitudes','grid_cells','spatial_blocks','embeddings')

def load(model, split, dim, count):
    with np.load(ROOT / model / f'{split}_flat_embeddings.npz', allow_pickle=False) as f:
        d = {k: f[k].copy() for k in FIELDS}
    if d['embeddings'].shape != (count, dim):
        raise ValueError(f'{model}/{split}: invalid shape {d["embeddings"].shape}')
    for k in FIELDS[:-1]:
        if d[k].shape != (count,):
            raise ValueError(f'Invalid metadata shape: {k}')
    if len(set(d['image_ids'].astype(str))) != count:
        raise ValueError('Duplicate image IDs')
    e = d['embeddings']
    if not np.isfinite(e).all() or not np.allclose(np.linalg.norm(e,axis=1),1,atol=1e-3):
        raise ValueError('Invalid embedding norms')
    for k, limit in [('latitudes',90),('longitudes',180)]:
        if not np.isfinite(d[k]).all() or np.any(np.abs(d[k]) > limit):
            raise ValueError(f'Invalid {k}')
    return d

def align(a,b):
    lookup = {str(x):i for i,x in enumerate(b['image_ids'])}
    ids = a['image_ids'].astype(str)
    if set(ids) != set(lookup):
        raise ValueError('Image ID sets differ')
    order = [lookup[x] for x in ids]
    b = {k:v[order] for k,v in b.items()}
    for k in FIELDS[:-1]:
        same = (np.allclose(a[k],b[k],atol=1e-7,rtol=0) if k in ('latitudes','longitudes') else np.array_equal(a[k].astype(str),b[k].astype(str)))
        if not same: raise ValueError(f'Metadata mismatch: {k}')
    return b

def normalize(s):
    # Row-wise min-max scaling; constant rows have no ranking information.
    lo = s.min(axis=1,keepdims=True)
    return (s-lo)/np.maximum(s.max(axis=1,keepdims=True)-lo,1e-12)

def rankings(s, train):
    return [unique_sequence_ranking(row,train['sequence_ids']) for row in s]

def cities(s,r,train,k):
    return [predict_city(rank,row,train,k,'uniform')[0] for row,rank in zip(s,r)]

def evaluate(name, scope, alpha, scores, ranks, predicted, train,val,k,weight):
    records=[]
    for i,(row,rank,city) in enumerate(zip(scores,ranks,predicted)):
        lat,lon,selected=predict_coordinates(rank,row,train,city,k,weight)
        truth=str(val['cities'][i])
        records.append(dict(image_id=str(val['image_ids'][i]),true_city=truth,predicted_city=city,city_correct=city==truth,predicted_latitude=lat,predicted_longitude=lon,error_m=haversine_m(val['latitudes'][i],val['longitudes'][i],lat,lon),selected_sequence_ids=json.dumps(train['sequence_ids'][selected].astype(str).tolist())))
    p=pd.DataFrame(records)
    m=dict(method=name,scope=scope,alpha=alpha,location_k=k,location_weighting=weight,**calculate_metrics(p.error_m))
    m['city_accuracy_pct']=float(p.city_correct.mean()*100) if scope!='oracle' else None
    m['balanced_city_accuracy_pct']=float(p.groupby('true_city').city_correct.mean().mean()*100) if scope!='oracle' else None
    m['correct_city_median_error_m']=float(p.loc[p.city_correct,'error_m'].median())
    return m,p

def main():
    print('GELOCATE AI — HYBRID VALIDATION')
    t=load('streetclip_retrieval','train',768,927)
    v=load('streetclip_retrieval','val',768,294)
    dt=align(t,load('dinov2_retrieval','train',384,927))
    dv=align(v,load('dinov2_retrieval','val',384,294))
    check_leakage(t,v)
    print('[SUCCESS] Both models aligned by image_id; metadata and norms verified')
    s=v['embeddings']@t['embeddings'].T
    d=dv['embeddings']@dt['embeddings'].T
    sr,dr=rankings(s,t),rankings(d,t)
    sc,dc=cities(s,sr,t,10),cities(d,dr,t,20)
    truth=v['cities'].astype(str)
    metrics=[]; predictions={}
    def run(name,scope,alpha,scores,ranks,pred,k=10,w='softmax_005'):
        m,p=evaluate(name,scope,alpha,scores,ranks,pred,t,v,k,w)
        m['config_id']=len(metrics)
        predictions[m['config_id']]=p
        metrics.append(m)
    run('streetclip_control','automatic',1,s,sr,sc)
    run('dinov2_control','automatic',0,d,dr,dc)
    for k in (1,3,5,10):
        for w in ('uniform','softmax_005'):
            run('A_streetclip_city_dinov2','automatic',0,d,dr,sc,k,w)
            run('streetclip_raw','oracle',1,s,sr,truth,k,w)
            run('dinov2_raw','oracle',0,d,dr,truth,k,w)
    sn,dn=normalize(s),normalize(d)
    for a in np.linspace(0,1,11):
        a=round(float(a),1)
        h=a*sn+(1-a)*dn
        r=rankings(h,t)
        for k in (1,3,5,10):
            for w in ('uniform','softmax_005'):
                run('B_fusion','automatic',a,h,r,sc,k,w)
                run('C_fusion','oracle',a,h,r,truth,k,w)
        print(f'Fusion alpha={a:.1f} completed')
    df=pd.DataFrame(metrics).sort_values(['median_error_m','mean_error_m','config_id'])
    OUT.mkdir(parents=True,exist_ok=True)
    df.to_csv(OUT/'hybrid_metrics.csv',index=False,encoding='utf-8-sig')
    controls=df[df.method.str.endswith('_control')]
    print('\nCONTROL RESULTS\n',controls.to_string(index=False))
    summary={}
    for label,subset in [('A',df[df.method.str.startswith('A_')]),('B',df[(df.method=='B_fusion') & (df.alpha>0) & (df.alpha<1)]),('oracle',df[df.scope=='oracle']),('automatic',df[df.scope=='automatic'])]:
        best=subset.iloc[0]; p=predictions[int(best.config_id)]
        summary[label]=json.loads(best.to_json())
        print(f'\nBEST {label.upper()}\n',best.to_string())
        p.to_csv(OUT/f'{label}_best_predictions.csv',index=False,encoding='utf-8-sig')
    best=summary['automatic']; p=predictions[best['config_id']]
    p.to_csv(OUT/'hybrid_best_predictions.csv',index=False,encoding='utf-8-sig')
    by=p.groupby('true_city').agg(images=('image_id','count'),city_accuracy=('city_correct','mean'),median_error_m=('error_m','median'),mean_error_m=('error_m','mean'))
    by.to_csv(OUT/'hybrid_best_by_city.csv',encoding='utf-8-sig')
    print('\nRESULTS BY CITY\n',by.to_string())
    print('\nORACLE FIXED CONFIGURATION (K=10, softmax)\n',df[(df.scope=='oracle') & (df.location_k==10) & (df.location_weighting=='softmax_005')].to_string(index=False))
    (OUT/'hybrid_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    print('\n[SUCCESS] HYBRID VALIDATION COMPLETED:',OUT)

if __name__=='__main__':
    main()
