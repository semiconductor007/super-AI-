"""Vendor only licensed tracking code and three FilterPy helpers; no environment upgrades."""
import argparse, ast, hashlib, json, pathlib, subprocess, zipfile

def sha(b): return hashlib.sha256(b).hexdigest()
def main():
    ap=argparse.ArgumentParser()
    for n in ['vendor','task-root']: ap.add_argument('--'+n,type=pathlib.Path,required=True)
    a=ap.parse_args(); upstream=a.vendor/'OC_SORT'; target=a.task_root/'participant/bb_ocsort_v1'
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=upstream,text=True).strip()
    assert commit=='8462e7e729a93ccd3bd995c0a79a890336cb3a0b'
    provenance={'OC_SORT':{'url':'https://github.com/noahcao/OC_SORT','commit':commit,'files':{}},
        'filterpy':{'version':'1.4.5','archive_sha256':sha((a.vendor/'filterpy-1.4.5.zip').read_bytes()),'functions':{}}}
    for name in ['ocsort.py','association.py','kalmanfilter.py']:
        raw=(upstream/'trackers/ocsort_tracker'/name).read_bytes()
        assert (target/name).read_bytes()==raw
        provenance['OC_SORT']['files'][name]=sha(raw)
    archive=zipfile.ZipFile(a.vendor/'filterpy-1.4.5.zip')
    names=archive.namelist()
    def member(suffix): return next(n for n in names if n.endswith(suffix))
    code='"""Unmodified helper functions extracted from FilterPy 1.4.5 (MIT)."""\nimport numpy as np\nfrom numpy import asarray, atleast_2d\nfrom scipy.stats import multivariate_normal\n_support_singular=True\n\n'
    for suffix,functions in [('/filterpy/common/helpers.py',['pretty_str','reshape_z']),('/filterpy/stats/stats.py',['logpdf'])]:
        raw=archive.read(member(suffix)); text=raw.decode('utf-8'); tree=ast.parse(text)
        for fun in functions:
            node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==fun)
            segment=ast.get_source_segment(text,node)
            code+=segment+'\n\n'
            provenance['filterpy']['functions'][fun]={'source_file':suffix,'source_file_sha256':sha(raw),'function_sha256':sha(segment.encode())}
    license_name=next(n for n in names if n.rsplit('/',1)[-1].lower().startswith('license'))
    (target/'LICENSE.filterpy').write_bytes(archive.read(license_name))
    (target/'filterpy_helpers.py').write_text(code,encoding='utf-8')
    # Keep tracker and Kalman algorithms unchanged; only import paths differ.
    path=target/'kalmanfilter.py'; raw=path.read_bytes()
    raw=raw.replace(b'from filterpy.stats import logpdf',b'from .filterpy_helpers import logpdf')
    raw=raw.replace(b'from filterpy.common import pretty_str, reshape_z',b'from .filterpy_helpers import pretty_str, reshape_z')
    path.write_bytes(raw)
    provenance['adaptations']=['Only two FilterPy helper imports changed; helper functions copied verbatim',
        'SciPy supports allow_singular; original FilterPy branch _support_singular=True',
        'lap absent; upstream association.py already falls back to scipy.optimize.linear_sum_assignment']
    (target/'upstream_source.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2),encoding='utf-8')
    print(commit)

if __name__=='__main__': main()
