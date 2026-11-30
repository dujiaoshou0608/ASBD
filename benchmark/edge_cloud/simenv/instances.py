import hashlib,json
from pathlib import Path
import numpy as np

def load_instance(path):
    with np.load(path,allow_pickle=False) as z:
        a=np.array(z['tasks'],dtype=np.float64);meta=json.loads(str(z['metadata'].item()))
    if meta.get('format_version')!=1 or meta.get('fields')!=['cpu','io','bandwidth','ram','timestamp','duration']:raise ValueError('unsupported instance format or column order')
    digest=hashlib.sha256(np.asarray(a,dtype='<f8').tobytes(order='C')).hexdigest()
    if digest!=meta.get('sha256') or len(a)!=meta.get('task_n'):raise ValueError('instance integrity check failed: '+str(path))
    if a.ndim!=2 or a.shape[1]!=6:raise ValueError('expected six task columns')
    return a,meta

def select_instances(manifest,split='validation',datasets=None,task_n=None,limit=None):
    path=Path(manifest);d=json.loads(path.read_text(encoding='utf8'))
    result=[]
    for f in d['files']:
        if f['split']!=split:continue
        if datasets and f['dataset'] not in datasets:continue
        if task_n is not None and f['task_n']!=task_n:continue
        p=(path.parent/f['path']).resolve()
        if not p.is_relative_to(path.parent.resolve()):raise ValueError('unsafe manifest path')
        if hashlib.sha256(p.read_bytes()).hexdigest()!=f['file_sha256']:raise ValueError('file checksum mismatch: '+str(p))
        a,meta=load_instance(p)
        if meta.get('split')!=split or meta.get('dataset')!=f['dataset']:raise ValueError('manifest metadata mismatch')
        result.append((p,a,meta))
        if limit and len(result)>=limit:break
    if not result:raise ValueError('no matching instances')
    return result
