import json
import re
import unicodedata


def normalize(text):
    return ''.join(unicodedata.normalize('NFC', text).upper().split())


class EthiopianValidator:
    def __init__(self, path=None, formats=None):
        definitions = {'formats': formats} if formats is not None else json.loads(path.read_text())
        self.formats = definitions['formats']
        self.serial_shapes = set(definitions.get('serial_shapes', []))
        if any(not re.fullmatch('[LD]{3,12}', shape) for shape in self.serial_shapes):
            raise ValueError('Serial shapes must contain 3 to 12 L or D positions')
        for f in self.formats:
            for key in ('id','source','region','category','layout','positions','required_fields','optional_fields'):
                if key not in f: raise ValueError(f'Missing format field: {key}')
            if not f['source'] or not f.get('verified',False):
                raise ValueError('Only verified definitions with a source may be enabled')
            if not 1 <= len(f['positions']) <= 32 or any(not p for p in f['positions']):
                raise ValueError('Format needs bounded allowed character positions')
            pattern=re.compile(f['pattern'])
            if not set(f['required_fields']) <= set(pattern.groupindex):
                raise ValueError('Required fields need named pattern groups')

    def matches_serial_shape(self, text):
        return ''.join('D' if char.isdigit() else 'L' for char in text) in self.serial_shapes

    def validate(self,text):
        text=normalize(text)
        matches=[]
        for f in self.formats:
            if len(text)!=len(f['positions']) or any(c not in allowed for c,allowed in zip(text,f['positions'])):
                continue
            m=re.fullmatch(f['pattern'],text)
            if m and all(m.groupdict().get(k) for k in f['required_fields']):
                matches.append((f,m.groupdict()))
        if len(matches)!=1: return {'format_valid':None,'plate_format':None}
        f,groups=matches[0]
        # Fields come from observed capture groups, not from guessed missing labels.
        return {'format_valid':True,'plate_format':f['id'],**{k:v for k,v in groups.items() if k in (
            'registration_number','region_code','category_code','ethiopic_text')}}

    def alternatives(self,result):
        pairs={'O':'0','Q':'0','D':'0','I':'1','L':'1','Z':'2','S':'5','B':'8','G':'6','T':'7'}
        pairs.update({v:''.join(k for k,x in pairs.items() if x==v) for v in set(pairs.values())})
        text=normalize(result.text)
        if len(result.character_confidences)!=len(text): return []
        alternatives=[]
        for f in self.formats:
            if len(text)!=len(f['positions']): continue
            candidate=list(text); changes=[]
            for i,(c,allowed) in enumerate(zip(text,f['positions'])):
                if c in allowed: continue
                options=[x for x in pairs.get(c,'') if x in allowed]
                if len(options)!=1 or result.character_confidences[i]>=.85: break
                candidate[i]=options[0]
                changes.append(dict(position=i,original=c,replacement=options[0],
                                    original_confidence=result.character_confidences[i],
                                    reason='verified_position_constraint',format=f['id'],source=f['source']))
            else:
                changed=''.join(candidate)
                if changes and self.validate(changed)['format_valid']:
                    alternatives.append({'text':changed,'corrections':changes})
        return alternatives[:3]
