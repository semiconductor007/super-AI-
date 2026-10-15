"""Sensitivity to FP counting only; NOT a reconstruction of the official scorer."""
import argparse, hashlib, json, pathlib

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--comparison',required=True,type=pathlib.Path)
    ap.add_argument('--output',required=True,type=pathlib.Path)
    a=ap.parse_args(); data=json.loads(a.comparison.read_text(encoding='utf-8'))
    result={'purpose':'FP-policy sensitivity only; not official MOTA or official score',
        'assumption':'Keep standard CLEAR matches, FN and IDSW fixed; count FP only on empty-GT frames. Actual official matching/IDF1 may differ.',
        'official_hint':'Original validate.py: GT有框帧的未匹配预测本不计FP; full external scorer unavailable',
        'comparison_sha256':hashlib.sha256(a.comparison.read_bytes()).hexdigest(),'variants':{}}
    for name,e in data['experiments'].items():
        x=e['combined']; c=x['CLEAR']; gt=c['CLR_TP']+c['CLR_FN']; blank=x['predictions_on_empty_gt_frames']
        result['variants'][name]={'GT_boxes':gt,'standard_FP':c['CLR_FP'],'FP_on_empty_GT':blank,
            'FP_on_nonempty_GT':c['CLR_FP']-blank,'FN':c['CLR_FN'],'IDSW':c['IDSW'],
            'standard_MOTA':c['MOTA'],'conditional_MOTA_not_official':1-(c['CLR_FN']+blank+c['IDSW'])/gt}
    result['conditional_MOTA_delta_not_official']=result['variants']['C1_ByteTrack']['conditional_MOTA_not_official']-result['variants']['B0']['conditional_MOTA_not_official']
    with a.output.open('x',encoding='utf-8') as f:
        json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
