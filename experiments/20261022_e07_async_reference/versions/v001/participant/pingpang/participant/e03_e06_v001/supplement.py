"""Supplement B0 without replacing its outputs or consulting event labels."""
def supplement(baseline, candidates, gap=10):
    if gap != 10:
        raise ValueError('This frozen comparison uses gap10')
    if any(b['frame_id'] < a['frame_id'] for a,b in zip(candidates,candidates[1:])):
        raise ValueError('Candidates must be chronological')
    additions = []
    for p in candidates:
        if all(abs(p['frame_id']-q['frame_id']) >= gap for q in baseline+additions):
            additions.append(dict(frame_id=p['frame_id'],x=p['x'],y=p['y']))
    result = sorted([dict(p) for p in baseline]+additions,key=lambda p:p['frame_id'])
    return result,additions
