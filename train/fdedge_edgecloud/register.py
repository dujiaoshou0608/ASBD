"""Add one factory branch. Never modifies train/common."""
from pathlib import Path
import ast,shutil,datetime
root=Path(__file__).resolve().parents[2];p=root/'benchmark/edge_cloud/simenv/policies.py'
s=p.read_text(encoding='utf8');tree=ast.parse(s)
if "# FDEDGE_FACTORY_V1" in s:print('Already registered');raise SystemExit
fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='create_policy')
if [x.arg for x in fn.args.args][:3]!=['name','config','checkpoint']:raise RuntimeError('Unexpected factory interface; no edit performed')
lines=s.splitlines(True);at=fn.body[0].lineno-1
branch="    # FDEDGE_FACTORY_V1\n    if name == 'fdedge':\n        from algorithms.fdedge.agent import make_policy\n        return make_policy(config, checkpoint=checkpoint, **kwargs)\n"
lines.insert(at,branch);new=''.join(lines);ast.parse(new)
shutil.copy2(p,p.with_name(p.name+'.before_fdedge_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S')+'.bak'))
p.write_text(new,encoding='utf8');print('REGISTERED fdedge. Existing experiment CLI choices may need fdedge added separately.')
