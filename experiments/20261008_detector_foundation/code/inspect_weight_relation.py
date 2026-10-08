"""Read-only CPU comparison of ONNX learned tensors against existing checkpoints.

Minimal protobuf wire reader avoids installing ONNX. Matches named layer paths,
including exported Conv+BatchNorm fusion and Linear transposes. Unmapped tensors
are reported; partial agreement must not be called full model equivalence.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def varint(data, offset):
    result=0; shift=0
    while True:
        value=data[offset];offset+=1;result|=(value&127)<<shift
        if not value&128:return result,offset
        shift+=7


def fields(data):
    offset=0
    while offset<len(data):
        tag,offset=varint(data,offset);number,wire=tag>>3,tag&7
        if wire==0:value,offset=varint(data,offset)
        elif wire==2:
            length,offset=varint(data,offset);value=data[offset:offset+length];offset+=length
        elif wire in (1,5):
            length=8 if wire==1 else 4;value=data[offset:offset+length];offset+=length
        else:raise ValueError('Unsupported protobuf wire '+str(wire))
        yield number,wire,value


def tensor(data):
    dimensions=[];name=None;raw=None;kind=None
    for number,wire,value in fields(data):
        if number==1:
            if wire==0:dimensions.append(value)
            else:
                offset=0
                while offset<len(value):item,offset=varint(value,offset);dimensions.append(item)
        elif number==2:kind=value
        elif number==8:name=value.decode('utf-8')
        elif number==9:raw=value
    if kind==1 and raw is not None:return name,np.frombuffer(raw,dtype='<f4').reshape(dimensions)
    return name,None


def graph(path):
    body=next(v for n,w,v in fields(path.read_bytes()) if n==7)
    tensors={};nodes=[]
    for number,wire,value in fields(body):
        if number==5:
            name,array=tensor(value)
            if array is not None:tensors[name]=array
        elif number==1:
            node=dict(inputs=[])
            for n,w,v in fields(value):
                if n==1:node['inputs'].append(v.decode('utf-8'))
                elif n==3:node['name']=v.decode('utf-8')
                elif n==4:node['op']=v.decode('utf-8')
            nodes.append(node)
    return tensors,nodes


def layer_path(name):
    parts=name.strip('/').split('/')[1:-1]
    return '.'.join(p for i,p in enumerate(parts) if i==len(parts)-1 or not parts[i+1].startswith(p+'.'))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--onnx',type=Path,required=True)
    ap.add_argument('--pretrained',type=Path)
    ap.add_argument('--trained',type=Path)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise ValueError('Refuse overwrite inspection')
    tensors,nodes=graph(a.onnx)
    import torch
    torch.set_num_threads(1)
    results={}
    for label,path in [('pretrained',a.pretrained),('trained',a.trained)]:
        if path is None or not path.exists():
            results[label]=dict(status='NOT PRESENT');continue
        checkpoint=torch.load(path,map_location='cpu',weights_only=True)
        state=checkpoint.get('model_state_dict',checkpoint)
        state={key.removeprefix('module.'):v.detach().cpu().numpy() for key,v in state.items()}
        compared=[];mapped=set();unmapped_nodes=[]
        for node in nodes:
            if node.get('op') not in ('Conv','MatMul','Gemm'):continue
            if len(node['inputs'])<2 or node['inputs'][1] not in tensors:continue
            module=layer_path(node.get('name',''))
            weight_key=module+'.weight'
            if weight_key not in state:
                unmapped_nodes.append(dict(name=node.get('name'),layer=module));continue
            expected=state[weight_key]
            bias=state.get(module+'.bias',np.zeros(expected.shape[0],dtype=np.float32))
            if node['op']=='Conv':
                head,_,tail=module.rpartition('.')
                if tail.startswith('conv'):
                    bn=(head+'.' if head else '')+'bn'+tail[4:]
                elif tail.isdigit():bn=(head+'.' if head else '')+str(int(tail)+1)
                else:bn='NO_BN'
                if bn+'.running_var' in state:
                    scale=state[bn+'.weight']/np.sqrt(state[bn+'.running_var']+np.float32(1e-5))
                    expected=expected*scale.reshape((-1,)+(1,)*(expected.ndim-1))
                    bias=(bias-state[bn+'.running_mean'])*scale+state[bn+'.bias']
            elif node['op']=='MatMul':expected=expected.T
            for index,want in [(1,expected), *(([(2,bias)] if node['op']=='Conv' and len(node['inputs'])>2 else []))]:
                name=node['inputs'][index];observed=tensors.get(name)
                if observed is None:continue
                if observed.shape!=want.shape:
                    compared.append(dict(tensor=name,node=node['name'],shape_mismatch=True));continue
                delta=float(np.max(np.abs(observed-want))) if observed.size else 0.0
                mapped.add(name);compared.append(dict(tensor=name,node=node['name'],max_absolute_difference=delta,
                                                    agreement_at_1e6=bool(np.allclose(observed,want,rtol=1e-6,atol=1e-6))))
        unaccounted=[name for name,values in tensors.items() if values.size>1 and name not in mapped]
        results[label]=dict(checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),compared_tensors=len(compared),
            agreeing_tensors=sum(c.get('agreement_at_1e6',False) for c in compared),unmapped_nodes=unmapped_nodes,
            unaccounted_float_initializers=unaccounted,details=compared,
            all_accounted_learned_float_initializers_agree=bool(compared) and not unaccounted and all(c.get('agreement_at_1e6',False) for c in compared))
    result=dict(onnx_sha256=hashlib.sha256(a.onnx.read_bytes()).hexdigest(),float_initializers=len(tensors),nodes=len(nodes),
        results=results,inspection_device='CPU only',
        limitation='Agreement of exported learned tensors is not proof of identical preprocessing, decoder, FP16 runtime, or final predictions.')
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:{key:v for key,v in x.items() if key not in ('details','unmapped_nodes','unaccounted_float_initializers')} for k,x in results.items()}))
