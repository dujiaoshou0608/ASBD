import numpy as np
def prepare(manifest,datasets,sizes):
    from simenv.instances import select_instances
    prepared=[]
    for ds in datasets:
        tr=select_instances(manifest,'train',[ds]);va=select_instances(manifest,'validation',[ds])
        tr=[r for r in tr if len(r[1]) in sizes];va=[r for r in va if len(r[1]) in sizes]
        # Check provenance and overlap across ALL requested scales, including
        # nested prefixes. Repetition WITHIN a split is allowed and disclosed.
        idsets=[];snapshots=set()
        for rows in (tr,va):
            ids=set()
            for _,a,m in rows:
                source_ids=list(map(str,m.get('source_ids',[])))
                if len(source_ids)!=len(a) or len(set(source_ids))!=len(a):raise ValueError('Missing/duplicate source IDs')
                ids.update(source_ids)
                if not m.get('source_sha256'):raise ValueError('Missing source fingerprint')
                snapshots.add(m['source_sha256'])
            idsets.append(ids)
        if len(snapshots)!=1 or idsets[0]&idsets[1]:raise ValueError('Train/validation provenance or overlap error: '+ds)
        for n in sizes:
            nt=sum(len(a)==n for _,a,_ in tr);nv=sum(len(a)==n for _,a,_ in va)
            if not nt or not nv:raise ValueError('%s N=%d missing train/validation'%(ds,n))
            print('%s N=%d train=%d validation=%d'%(ds,n,nt,nv),flush=True)
        prepared.append((ds,tr,va))
    return prepared

