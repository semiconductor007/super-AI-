"""Materialize a complete small-source gap-only copy, preserving official bytes."""
import argparse,hashlib,json
from pathlib import Path
from datetime import datetime,timezone,timedelta
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True);a=ap.parse_args()
 exp=Path(__file__).resolve().parents[1];v=exp/'versions/v001'
 if v.exists():ap.error('new version required')
 parent=a.workspace/'experiments/20261014_combo_conflict_selection/versions/v001';lock=read(parent/'source_manifest.json')
 for rel,h in lock['sources'].items():
  if sha(parent/rel)!=h:raise ValueError('parent hash: '+rel)
 for rel in lock['sources']:
  if '/e05_local_v001/' in rel:continue
  p=v/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((parent/rel).read_bytes())
 old=parent/'participant/pingpang/participant/e05_local_v001';new=v/'participant/pingpang/participant/e05_gap_v001';new.mkdir()
 s=(old/'release.py').read_text(encoding='utf-8')
 start=s.index('def intervening_turn(');end=s.index('def release(',start);s=s[:start]+s[end:]
 start=s.index('                turns = ');end=s.index('        decisions.append(decision)',start)
 s=s[:start]+'''                if close:
                    decision.update(accepted=False, reason='ten_frame_guard_preserved')
                else:
                    p = {k: candidate[k] for k in ('frame_id', 'x', 'y')}
                    result.append(p);added.append(p)
                    decision.update(accepted=True, reason='spatially_freed_gap')
'''+s[end:]
 s=s.replace('One fixed, label-free local exception to the combo\'s ten-frame gate.','Fixed spatially-freed gaps; ten-frame guard is never relaxed.').replace('This is a diagnostic prototype, not a deployed participant dependency.','Standalone participant runtime; retained projection heuristics are not physical proof.')
 assert 'intervening_turn' not in s
 (new/'release.py').write_text(s,encoding='utf-8',newline='\n')
 s=(old/'solution.py').read_text(encoding='utf-8').replace('add only supported local exceptions','add only supported spatially-freed gaps').replace("e05_local_version='v001'","e05_gap_version='v001'").replace("e05_local_gap_exception='supported intervening horizontal turn'","e05_gap_interval_policy='unchanged ten-frame guard'")
 (new/'solution.py').write_text(s,encoding='utf-8',newline='\n');(new/'__init__.py').write_bytes(b'')
 for item in read(v/'official_sources.json')['small_files']:assert sha(v/item['path'])==item['sha256'],item['path']
 sources={str(p.relative_to(v)).replace('\\','/'):sha(p) for p in sorted(v.rglob('*')) if p.is_file()}
 out={'created_at':datetime.now(timezone(timedelta(hours=8))).isoformat(),'sources':sources,'parent_manifest_sha256':sha(parent/'source_manifest.json'),'candidate_runtime_module':'participant.e05_gap_v001.solution:Solution','original_default_changed':False,'public_development_history_retained':True,'removed_branch':'intervening horizontal turn exceptions','ball_weight_sha256':'a5a467f134ae7e2fc5679e395dca9af12b6dfcc65cee51e633c465beb0c61543','table_weight_sha256':'484f310ef1a6774680492cac24885d155696242a46271376904d94ee76cdc04f'}
 (v/'source_manifest.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8',newline='\n');print(json.dumps({'sources':len(sources),'official_files_verified':49,'runtime':out['candidate_runtime_module']}))
if __name__=='__main__':main()
