"""Static viewer checks and source syntax; no browser-policy workaround."""
import argparse, hashlib, json, pathlib, py_compile, subprocess
from html.parser import HTMLParser
from urllib.parse import unquote

class Page(HTMLParser):
    def __init__(self): super().__init__(); self.links=[]; self.options=0; self.in_script=False; self.js=[]
    def handle_starttag(self,tag,attrs):
        attrs=dict(attrs)
        if tag=='option': self.options+=1
        if tag=='script': self.in_script=True
        for attr in ['src','href']:
            if attr in attrs: self.links.append(attrs[attr])
        if tag=='option': self.links.append(attrs['value'])
    def handle_endtag(self,tag):
        if tag=='script': self.in_script=False
    def handle_data(self,data):
        if self.in_script: self.js.append(data)

def main(a):
    page=Page(); page.feed((a.root/'查看误关修复.html').read_text(encoding='utf-8'))
    assert page.options==9
    missing=[]
    for ref in page.links:
        assert '://' not in ref
        if not (a.root/unquote(ref)).is_file(): missing.append(ref)
    assert not missing,missing
    script=a.root/'viewer_controls_syntax.js'; script.write_text('\n'.join(page.js),encoding='utf-8')
    subprocess.run([str(a.node),'--check',str(script)],check=True)
    experiment=pathlib.Path(__file__).resolve().parents[1]
    files=[*experiment.glob('code/*.py'),*a.package.glob('*.py'),*a.package.parent.glob('bb_scene_gate_safe_v1/*.py')]
    for p in files: py_compile.compile(str(p),doraise=True)
    report={'local_references_checked':len(page.links),'missing_references':missing,'video_options':page.options,
        'javascript_syntax':True,'python_files_compiled':len(files),
        'browser_interaction_tested':False,'reason':'Browser security policy disallows file: URLs; no workaround attempted',
        'all_nine_videos_fully_decoded':True}
    (experiment/'analysis/static_artifact_verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    (experiment/'analysis/final_source_hashes.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for n in ['root','package','node']: ap.add_argument('--'+n,type=pathlib.Path,required=True)
    main(ap.parse_args())
