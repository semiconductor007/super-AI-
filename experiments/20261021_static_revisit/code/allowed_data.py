"""Select by video ID before parsing any object payload or opening an NPZ.

The historical inventories are pretty-printed JSON. Unselected object bodies
are streamed past without JSON decoding or retaining their labels in memory.
Fail closed if that known layout changes; never fall back to loading all data.
"""
import json


def header(path, key):
    lines=[]
    with path.open(encoding='utf-8-sig') as stream:
        for line in stream:
            if line.rstrip() == f'  "{key}": [':
                return json.loads(''.join(lines).rstrip().rstrip(',')+'}')
            lines.append(line)
    raise ValueError(f'Array not found: {key}')


def select_objects(path, key, allowed, protected):
    assert not allowed & protected
    active=False
    with path.open(encoding='utf-8-sig') as stream:
        for line in stream:
            if not active:
                active=line.rstrip()==f'  "{key}": ['
                continue
            if line.rstrip() in ('  ]','  ],'):
                return
            if line.rstrip() != '    {':
                raise ValueError('Unexpected inventory layout at object start')
            identity=next(stream)
            prefix='      "video_id": '
            if not identity.startswith(prefix):
                raise ValueError('video_id must precede the payload')
            vid=json.loads(identity[len(prefix):].strip().rstrip(','))
            if vid not in allowed and vid not in protected:
                raise ValueError(f'Unclassified video: {vid}')
            take=vid in allowed
            selected=[line,identity] if take else None
            for body in stream:
                if body.rstrip() in ('    }','    },'):
                    if take:
                        selected.append('    }\n')
                        value=json.loads(''.join(selected))
                        assert value['video_id'] in allowed and value['video_id'] not in protected
                        yield value
                    break
                if take:
                    selected.append(body)
            else:
                raise ValueError('Truncated inventory object')
    raise ValueError('Truncated inventory array')
