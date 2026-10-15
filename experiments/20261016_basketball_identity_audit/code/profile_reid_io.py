"""Independent actual augmentation I/O profile; leave running fixed training unmodified."""
import argparse,cProfile,io,json,pathlib,pstats,random,time
import numpy as np
from PIL import Image
from train_reid import image_tensor

def main(a):
    rows=[json.loads(s) for s in (a.data/'crops.jsonl').read_text(encoding='utf-8').splitlines()]
    rows=[r for r in rows if r['subset']=='train']; selected=random.Random(20261016).sample(rows,200)
    profiler=cProfile.Profile(); rng=random.Random(20261016); timer=time.perf_counter(); profiler.enable()
    normal=[image_tensor(r['crop'],rng).numpy() for r in selected]
    profiler.disable(); ordinary=time.perf_counter()-timer
    text=io.StringIO(); pstats.Stats(profiler,stream=text).sort_stats('tottime').print_stats(15)
    timer=time.perf_counter(); cache={}
    for r in selected:
        with Image.open(r['crop']) as image: cache[r['crop']]=image.convert('RGB')
    load=time.perf_counter()-timer
    original=Image.open
    try:
        Image.open=lambda path:cache[path].copy()
        rng=random.Random(20261016); timer=time.perf_counter()
        cached=[image_tensor(r['crop'],rng).numpy() for r in selected]
        cache_time=time.perf_counter()-timer
    finally: Image.open=original
    assert all(np.array_equal(a,b) for a,b in zip(normal,cached))
    report={'sampled_train_images':len(selected),'ordinary_augmentation_sec':ordinary,'cache_load_sec':load,
        'cached_augmentation_sec':cache_time,'augmentation_equal_same_rng':True,
        'scope':'Independent CPU image pipeline; running GPU training unchanged, not model/inference speed',
        'selected_paths':[r['crop'] for r in selected]}
    a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    a.output.with_suffix('.txt').write_text(text.getvalue(),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='selected_paths'},indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',type=pathlib.Path,required=True); p.add_argument('--output',type=pathlib.Path,required=True)
    main(p.parse_args())
