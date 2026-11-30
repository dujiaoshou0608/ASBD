"""Synthetic engineering checks only. Never reads the user's test instances."""
from __future__ import annotations
import argparse,ast,copy,hashlib,json,subprocess,sys,tempfile
from pathlib import Path
from pressure_training import *
from pressure_backends import PSBackend,GATBackend,episode_transitions

def synthetic_manifest(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True);files=[]
    for split,offset in [('train',0),('validation',1000)]:
        for n in (12,18):
            # Overlapping prefixes within a split are intentional; splits are disjoint.
            tasks=np.array([[.6,.1,.1,.6,float(i//4*3),3.+i%3] for i in range(n)],dtype=float)
            meta=dict(format_version=1,fields=['cpu','io','bandwidth','ram','timestamp','duration'],
                      dataset='synthetic',split=split,task_n=n,source_ids=list(range(offset,offset+n)),
                      source_sha256='synthetic-source-not-real-data',
                      sha256=hashlib.sha256(np.asarray(tasks,dtype='<f8').tobytes(order='C')).hexdigest())
            path=root/('%s_%d.npz'%(split,n));np.savez_compressed(path,tasks=tasks,metadata=json.dumps(meta))
            files.append(dict(split=split,dataset='synthetic',task_n=n,path=path.name,file_sha256=sha(path)))
    # A trap: an attempted test-file read fails immediately, even though the manifest lists it.
    files.append(dict(split='test',dataset='synthetic',task_n=12,path='DO_NOT_READ_TEST_FILE.npz',file_sha256='not-a-file'))
    path=root/'manifest.json';write(path,dict(files=files));return path

def assert_equal(a,b):
    if isinstance(a,torch.Tensor):torch.testing.assert_close(a,b,rtol=0,atol=0)
    elif isinstance(a,np.ndarray):np.testing.assert_array_equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:assert_equal(a[k],b[k])
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for x,y in zip(a,b):assert_equal(x,y)
    else:assert a==b,(a,b)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',default=str(ROOT/'train/pressure_check'))
    ap.add_argument('--config',default=str(ROOT/'train/config.json'));a=ap.parse_args()
    torch.set_num_threads(1);cfg=Config.load(a.config,seed=2026);dependency_check(cfg)
    report=dict(status='running',scope='synthetic engineering checks; no real-data performance claim',checks={},
                runtime=dict(python=sys.version.split()[0],torch=str(torch.__version__),numpy=np.__version__))
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix='baseline_pressure_') as td:
            td=Path(td);manifest=synthetic_manifest(td/'data');tr,va=prepare(manifest,'synthetic',[12,18])
            report['checks']['train_validation_only_test_trap']=True
            bad=copy.deepcopy(va);bad[0][2]['source_ids']=list(tr[0][2]['source_ids'])
            # Test disjointness by rewriting a valid, hash-consistent validation file.
            meta=bad[0][2];bp=bad[0][0]
            original_bytes=bp.read_bytes();manifest_bytes=manifest.read_bytes()
            np.savez_compressed(bp,tasks=bad[0][1],metadata=json.dumps(meta))
            md=json.loads(manifest.read_text())
            for f in md['files']:
                if f['path']==bp.name:f['file_sha256']=sha(bp)
            write(manifest,md)
            try:prepare(manifest,'synthetic',[12,18])
            except ValueError as e:assert 'overlap' in str(e)
            else:raise AssertionError('Leakage accepted')
            bp.write_bytes(original_bytes);manifest.write_bytes(manifest_bytes)
            report['checks']['overlap_rejected']=True
            plan=[choose_episode(ep,tr,[12,18],SCENARIOS) for ep in range(1,7)]
            assert {(len(r[1]),s) for r,s in plan}=={(n,s) for n in (12,18) for s in SCENARIOS}
            report['checks']['cartesian_scenario_size_cycle']=True
            # Read only the MOSS scenario function, if installed, without importing its training dependencies.
            moss=ROOT/'train/moss_edgecloud/train.py'
            if moss.is_file():
                tree=ast.parse(moss.read_text(encoding='utf8'));node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='scenario')
                space={'np':np};exec(compile(ast.Module(body=[node],type_ignores=[]),str(moss),'exec'),space)
                for _,tasks,_ in tr:
                    for sc in SCENARIOS:assert scenario(tasks,cfg,sc)==space['scenario'](tasks,cfg,sc)
                report['checks']['matches_installed_moss_scenario']=True
            else:report['checks']['matches_installed_moss_scenario']='not present; canonical MOSS schedule used'
            for alg in ('psnet','gat_madrl'):
                args=parser(alg).parse_args(['--manifest',str(manifest),'--datasets','synthetic','--task-counts','12',
                      '--episodes','6','--validate-every','3','--batch-size','4','--updates-per-episode','2',
                      '--replay-capacity','100','--out',str(td/alg/'continuous'),'--config',a.config])
                smoke(alg,cfg,args)
                report['checks'][alg+'_pressure_onset_release_capacity']=True
                torch.manual_seed(2026);np.random.seed(2026)
                backend=make_backend(alg,cfg,'synthetic',args)
                tasks=tr[0][1];policy=backend.policy(2026,explore=True)
                env=Monitor(tasks,cfg,scenario(tasks,cfg,'cpu'));r=env.run(policy);score(r,cfg)
                if alg=='gat_madrl':
                    before=copy.deepcopy(backend.learner.actor.state_dict())
                    transitions=episode_transitions(policy.trace,r,cfg.time_scale)
                    assert np.isclose(sum(float(x[3]) for x in transitions),-(r['metrics']['avg_response']+r['metrics']['makespan'])/cfg.time_scale,rtol=1e-6)
                stats=backend.update(policy,r,args)
                assert stats['actor_learning_signal']
                if alg=='psnet':assert all(x>0 for x in stats['gradient_norms'][:2]) and all(x>0 for x in stats['actor_delta_l2'])
                else:assert any(not torch.equal(v,before[k]) for k,v in backend.learner.actor.state_dict().items())
                report['checks'][alg+'_actual_actor_update']=True
                if alg=='psnet':
                    single=np.array([[.1,.1,.1,.1,0.,1.]])
                    p=backend.policy(2026,explore=True);res=Monitor(single,cfg,None).run(p)
                    st=backend.update(p,res,args)
                    assert not st['actor_learning_signal'] and st['actor_delta_l2']==[0.,0.]
                    report['checks']['psnet_singleton_not_claimed_as_learning']=True
                state_before=rng_state();evaluate(backend,cfg,va[:1],SCENARIOS,12026);assert_equal(state_before,rng_state())
                report['checks'][alg+'_validation_rng_isolation']=True
                train,val=prepare(manifest,'synthetic',[12])
                s1=run(args,alg,cfg,'synthetic',train,val)
                args.out=str(td/alg/'split');args.episodes=3
                run(args,alg,cfg,'synthetic',train,val)
                args.episodes=6;args.resume=True
                s2=run(args,alg,cfg,'synthetic',train,val)
                leaf=Path('seed_2026/synthetic')/alg
                c=torch.load(td/alg/'continuous'/leaf/'resume.pt',map_location='cpu',weights_only=False)
                d=torch.load(td/alg/'split'/leaf/'resume.pt',map_location='cpu',weights_only=False)
                for key in ('backend','rng','selected','best','best_episode','counts'):assert_equal(c[key],d[key])
                assert s1['checkpoint_replay_pass'] and s2['checkpoint_replay_pass']
                assert s1['all_size_scenario_pairs_seen'] and s1['actor_learning_episodes']>0
                report['checks'][alg+'_checkpoint_replay_and_exact_resume']=True
                args.validate_every=2
                try:run(args,alg,cfg,'synthetic',train,val)
                except ValueError as e:assert 'Resume' in str(e)
                else:raise AssertionError('Changed resume contract accepted')
                report['checks'][alg+'_changed_resume_rejected']=True
                report['checks'][alg+'_selected_format']=torch.load(td/alg/'continuous'/leaf/backend.filename,map_location='cpu',weights_only=True)['format']
            # Parse all new Python using Python 3.9 grammar.
            for p in (ROOT/'train/common').glob('pressure_*.py'):ast.parse(p.read_text(encoding='utf8'),feature_version=(3,9))
            report['checks']['python39_syntax']=True
        report['status']='passed'
    except Exception as e:
        report['status']='failed';report['error']=repr(e);raise
    finally:write(out/'verification_report.json',report)
    print('VERIFY PASS '+str(out/'verification_report.json'),flush=True)

if __name__=='__main__':main()
