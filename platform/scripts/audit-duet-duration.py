#!/usr/bin/env python3
"""Audit the two published DuET samples without relying on renderer or XML IDs."""
import argparse
import json
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path
import xml.etree.ElementTree as E
def read(p):
    res=defaultdict(list)
    for part in E.parse(p).getroot().findall('part'):
        div=1
        for m in part.findall('measure'):
            num=m.attrib['number']; t=F(0); last=F(0)
            for e in m:
                if e.tag=='attributes':
                    div=int(e.findtext('divisions',str(div))); continue
                length=F(e.findtext('duration','0'))/div
                if e.tag in ('backup','forward'):
                    t+=length*(-1 if e.tag=='backup' else 1); continue
                if e.tag!='note': continue
                if e.find('chord') is None:
                    last=t; t+=length
                p=e.find('pitch')
                if p is None: continue
                pitch=12*(int(p.findtext('octave'))+1)+dict(C=0,D=2,E=4,F=5,G=7,A=9,B=11)[p.findtext('step')]+int(p.findtext('alter','0'))
                # Preserve written note segments rather than merge ties; positions are measure-relative quarter notes.
                res[(num,last,pitch)].append(length)
    return {k:tuple(sorted(v)) for k,v in res.items()}

platform = Path(__file__).resolve().parents[1]
manifest = platform / 'data/amt/experiments.json'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--write', action='store_true')
args = parser.parse_args()
data = json.loads(manifest.read_text())
run = next(run for run in data['experiments'] if run['id'] == 'asap-duet-benchmark')
conditions = [c['id'] for c in run['conditions']]
assert conditions == ['baseline', 'sft50', 'grpo50']
for sample in run['samples']:
    paths = [sample['reference']['musicxml']] + [c['outputs'][sample['id']]['musicxml'] for c in run['conditions']]
    ref, base, sft, grpo = [read(platform / 'site' / path) for path in paths]
    others = [sft, grpo]
    def first_four(notes):
        return {k:v for k,v in notes.items() if int(k[0]) <= 4}
    changes = [sorted(set(base) & set(notes), key=lambda k:(int(k[0]), k[1], k[2])) for notes in others]
    changes = [[k for k in keys if base[k] != notes[k]] for keys, notes in zip(changes, others)]
    # Illustrations, not estimated rates: choose first unambiguous fix and first
    # regression per arm; a note position is included only once across arms.
    examples = set()
    for keys, new in zip(changes, others):
        comparable = [k for k in keys if all(len(n.get(k, ())) == 1 for n in [ref, base] + others)]
        for predicate in [lambda k: new[k] == ref[k], lambda k: base[k] == ref[k]]:
            choice = next((k for k in comparable if predicate(k)), None)
            if choice is not None:
                examples.add(choice)
    audit = {
        'first_four_identical': all(first_four(base) == first_four(n) for n in others),
        'changed_at_shared_positions': [len(k) for k in changes],
        'examples': [
            {'measure': int(k[0]), 'offset': str(k[1]), 'pitch': k[2],
             'durations': [str(n[k][0]) for n in [ref, base] + others]}
            for k in sorted(examples, key=lambda k:(int(k[0]), k[1], k[2]))],
    }
    if args.write:
        sample['duration_audit'] = audit
    elif sample.get('duration_audit') != audit:
        raise SystemExit(f"{sample['id']}: regenerate DuET duration audit with --write")
if args.write:
    manifest.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
else:
    print('DuET MusicXML duration audit matches manifest')
