"""Recover an unambiguous ordered selection without another API request."""
import json

def normalize(reply, targets):
    value=json.loads(reply.strip().removeprefix(chr(96)*3+'json').removesuffix(chr(96)*3))
    if isinstance(value,list) and len(value)==1 and isinstance(value[0],dict) and 'groups' in value[0]:
        value=value[0]
    if isinstance(value,dict):
        result=value.copy()
    elif isinstance(value,list) and len(value)==len(targets):
        groups=[];reasons=[]
        for i,item in enumerate(value):
            if isinstance(item,list):
                groups.append(item)
                continue
            if not isinstance(item,dict):raise ValueError('invalid target record')
            if 'object' in item and item['object']!=targets[i]:raise ValueError('object order mismatch')
            if 'id' in item and 'object' in item:groups.append([item['id']])
            elif isinstance(item.get('groups'),list) and len(item['groups'])==1:groups.append(item['groups'][0])
            else:raise ValueError('ambiguous target mapping')
            if item.get('reason'):reasons.append(item['reason'])
        result=dict(groups=groups,reason=' | '.join(reasons))
    else:raise ValueError('invalid target count')
    result.setdefault('action','select')
    return result

def cached(d,targets):
    path=d/'decisions.jsonl'
    if not targets or not path.exists():return None
    entries=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for row in reversed(entries):
        if row.get('stage')=='subject' and row.get('reply'):
            return normalize(row['reply'],targets)
    return None
