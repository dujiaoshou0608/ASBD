"""Read-only DB audit, then export disjoint N2000 test windows. No training-data edits."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from pathlib import Path
import argparse,json,hashlib,sys
import numpy as np
from benchmark.edge_cloud.data import DataGenerator,_snapshot
from experiments.run_exp2 import read,write,sha,schedule,DATASETS
ROOT=Path(__file__).resolve().parents[1]

def candidates(raw,ids,lo,hi,excluded,n=2000):
    """Greedy maximum packing for contiguous fixed-size windows; do not split
    equal timestamps BETWEEN selected windows. Excluded tasks invalidate window.
    """
    blocked=np.array([str(x) in excluded for x in ids],dtype=np.int64)
    prefix=np.concatenate(([0],np.cumsum(blocked)));result=[];i=lo
    while i+n<=hi:
        if prefix[i+n]-prefix[i]:
            bad=np.flatnonzero(blocked[i:i+n]);i+=int(bad[-1])+1;continue
        # Skip no samples on performance grounds. Record invalid span later.
        result.append(i);last=raw[i+n-1,4];i+=n
        while i<hi and raw[i,4]<=last:i+=1
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference-manifest',default='datasets/standard/manifest.json')
    p.add_argument('--database-config',default='benchmark/edge_cloud/database.yaml')
    p.add_argument('--instances',type=int,default=30)
    p.add_argument('--out',default='datasets/exp2')
    p.add_argument('--audit-only',action='store_true')
    a=p.parse_args();ref=(ROOT/a.reference_manifest).resolve();old=read(ref)
    if old.get('status')!='ok':raise ValueError('Reference manifest incomplete')
    if not 2<=a.instances<=999:raise ValueError('instances must be 2..999')
    out=(ROOT/a.out).resolve();report_path=out.with_name(out.name+'_audit.json')
    if not a.audit_only and out.exists() and any(out.iterdir()):raise ValueError('Output nonempty; no overwrite')
    report=dict(protocol='exp2_sixstage_v2',requested_instances=a.instances,task_n=2000,datasets=[],status='checking')
    material=[]
    for ds in DATASETS:
        source=next(x for x in old['datasets'] if x['dataset']==ds)
        originals=sorted([f for f in old['files'] if f['dataset']==ds and f['split']=='test' and f['task_n']==2000],key=lambda x:x['run_index'])
        if len(originals)<3:raise ValueError('Reference must contain original three N2000 test windows')
        excluded=set();meta0=None
        for f in originals:
            path=ref.parent/f['path']
            if sha(path)!=f['file_sha256']:raise ValueError('Reference file changed')
            _,meta=DataGenerator.load_instance(path,expected_task_n=2000)
            excluded.update(str(v) for v in meta['source_ids']);meta0=meta
        kwargs=dict(resource_scale=meta0['resource_scale'],timestamp_scale=meta0['timestamp_scale'],duration_scale=meta0['duration_scale'],time_unit=meta0['time_unit'])
        with DataGenerator(ds,seed=2026,config_path=ROOT/a.database_config,**kwargs) as gen:
            raw,ids,digest,columns=_snapshot(gen)
            if digest!=source['source_sha256'] or len(raw)!=source['source_rows']:raise ValueError('Database differs from frozen reference: '+ds)
            lo,hi=source['splits']['test']['row_range']
            offsets=candidates(raw,ids,lo,hi,excluded)
            info=dict(dataset=ds,source_rows=len(raw),test_rows=hi-lo,excluded_old_task_ids=len(excluded),available_disjoint_windows=len(offsets),requested=a.instances)
            report['datasets'].append(info);print(ds,info,flush=True)
            if len(offsets)>=a.instances:
                selected=[offsets[int(i)] for i in np.linspace(0,len(offsets)-1,a.instances,dtype=int)]
                material.append((ds,source,raw,ids,digest,columns,kwargs,selected,excluded))
    report['status']='ready' if len(material)==len(DATASETS) else 'insufficient_disjoint_test_data'
    write(report_path,report);print('AUDIT:',report_path,flush=True)
    if report['status']!='ready':
        raise SystemExit('Not enough untouched disjoint test windows. Send audit JSON; do not enlarge test split or duplicate windows.')
    if a.audit_only:return
    out.mkdir(parents=True,exist_ok=True)
    manifest=dict(protocol='exp2_sixstage_v2',status='in_progress',instances_per_dataset=a.instances,task_n=2000,
        reference_manifest=str(ref),reference_sha256=sha(ref),datasets=[],files=[],audit=report,
        within_split_partial_overlap_allowed=False,independence_claimed=False)
    write(out/'manifest.json',manifest)
    for ds,source,raw,ids,digest,columns,kwargs,selected,excluded in material:
        seen=set()
        with DataGenerator(ds,seed=2026,config_path=ROOT/a.database_config,**kwargs) as gen:
            for index,offset in enumerate(selected):
                chosen_ids=ids[offset:offset+2000];ss=set(chosen_ids)
                if ss & seen or ss & excluded:raise AssertionError('Overlapping source IDs')
                seen.update(ss);name='N2000_R%03d'%index;relative=ds+'/test/'+name+'.npz'
                t=gen._record_instance(raw[offset:offset+2000],dict(table_rows=len(raw),row_range=source['splits']['test']['row_range'],
                    window_offset=offset,source_ids=chosen_ids,columns=columns,split='test',instance_id=ds+'/test/'+name,
                    run_index=index,source_sha256=digest,units_verified=False))
                schedule(float(t[:,4].max()))
                path=out/relative;gen.save_instance(path);replay,meta=DataGenerator.load_instance(path,expected_task_n=2000)
                if not np.array_equal(t,replay) or meta['source_ids']!=chosen_ids:raise AssertionError('Replay mismatch')
                manifest['files'].append(dict(path=relative,dataset=ds,split='test',task_n=2000,run_index=index,
                    row_range=[offset,offset+2000],file_sha256=sha(path),raw_time_min=float(raw[offset,4]),raw_time_max=float(raw[offset+1999,4])))
        manifest['datasets'].append(source);write(out/'manifest.json',manifest)
    manifest['status']='ok';write(out/'manifest.json',manifest);print('PREPARE PASS:',out/'manifest.json',flush=True)
if __name__=='__main__':
    try:main()
    except Exception as e:
        # Do not print database driver exceptions/credentials.
        if isinstance(e,(ValueError,AssertionError,FileNotFoundError)):print(type(e).__name__+': '+str(e),file=sys.stderr)
        else:print('Preparation failed: '+type(e).__name__+'. Check DB service/config and dependencies.',file=sys.stderr)
        raise SystemExit(1)
