import json,statistics
from statistics import median as md
from collections import Counter
from audit import grouped
a=[json.loads(l) for l in open('formal/raw.jsonl')]
b=[json.loads(l) for l in open('followup/raw.jsonl')]
def collapse(rows):
 return [sorted(group,key=lambda r:r['seconds'])[len(group)//2] for key,group in grouped(rows,'method','n','shape','family','seed','sigma').items()]
for label in ['frozen','outer','replay','fresh','live','wdbc']:
 rows=[r for r in a+b if r['task']==label]
 for r in rows:
  r.setdefault('shape',0);r.setdefault('sigma',.1)
 rs=collapse(rows)
 print(label,len(rows),len(rs))
 for (m,),g in grouped(rs,'method').items():
  print(m,'ok',sum(r['status']=='pass' for r in g),'ms',round(md(r['seconds'] for r in g)*1000,3), 'prox/newton/pg/switch/outer',*[md(r['counts'].get(k,0) for r in g) for k in ['prox','newton','pg','switch']],md(r.get('updates',0) for r in g),'totalSSN',sum(r['counts'].get('newton',0) for r in g),'fb',sum(r['counts'].get('outer_fallback',0) for r in g))
  if m in ['Wait','Reset']:
   print('Switches',Counter(e['reason'] for r in g for item in r.get('history',[r]) for e in item['events']), 'failed',[(r['family'],r['n'],r['seed'],r['sigma']) for r in g if r['status']!='pass'])
 if label=='replay':continue
 if label=='wdbc':
  for (i,),q in grouped(rs,'seed').items():print(i,[(r['method'],r['updates'],round(r['seconds']*1e3,3),r['counts'].get('newton',0)) for r in q])
 pairs=[]
 for key,g in grouped(rs,'n','shape','family','seed','sigma').items():
  d={r['method']:r for r in g}
  pairs.append(d)
 for left,right in [('Reset','Geom'),('Wait','Geom'),('Wait','Reset'),('Wait','Direct'),('Wait','FBE'),('Reset','Direct')]:
  if left not in pairs[0]:continue
  match=[d for d in pairs if d[left]['status']==d[right]['status']=='pass']
  ratio=[d[left]['seconds']/d[right]['seconds'] for d in match]
  print(left,right,len(match),sum(q<1 for q in ratio),round(md(ratio),3),[round(value,3) for value in statistics.quantiles(ratio,n=4,method='inclusive')])
 if label=='fresh':
  for key,g in grouped(rs,'family','shape').items():print(key,[(m,sum(r['status']=='pass' for r in s),md(r['counts'].get('newton',0) for r in s),round(md(r['seconds'] for r in s)*1000,2)) for (m,),s in grouped(g,'method').items() if m in ['Reset','Wait','Geom']])


from statistics import median as med
from collections import Counter
from audit import grouped
from pathlib import Path
import json
data=json.loads(Path('reference_checks.json').read_text())
raw=[json.loads(line) for f in ['formal','followup'] for line in Path(f,'raw.jsonl').read_text().splitlines()]
for (s,),g in grouped([r for r in data if r['mode']=='path'],'scale').items():
 print(s,len(g),max(r['E']/r['step'] for r in g),*(med(r[k] / r['step']**i for r in g) for k,i in [('b',1),('dist',1),('error',0),('gap',0)]),med(r['error']/r['gap'] for r in g),[sum(r['b']<=tol*r['step'] for r in g) for tol in (1e-3,1e-6)])
 if s==.5:
  print('ranges',[(min(r[k]/r['step'] for r in g),max(r[k]/r['step'] for r in g)) for k in ('b','dist')])
  for key,t in grouped(g,'family').items():
   print(key, med(r['error']/r['gap'] for r in t),med(r['dist']/r['step'] for r in t),med(r['b']/r['step'] for r in t))
for key,g in grouped([r for r in data if r['mode']=='switch'],'method','sigma').items():
 print(key,len(g), 'max b/T',max(r['b']/r['budget'] for r in g),'med b/T',med(r['b']/r['budget'] for r in g),'max E/T',max(r['E']/r['budget'] for r in g))
for key,g in grouped([r for r in raw if r['task']=='fresh' and r['rep']==0],'method','sigma').items():
 print(key, 'pass',sum(r['status']=='pass' for r in g), 'work',sum(r['counts'].get('newton',0) for r in g), round(1000*med(med(r['seconds'] for r in reps) for reps in grouped([r for r in raw if r['task']=='fresh' and (r['method'],r['sigma'])==key],'family','n','shape','seed').values()),3))
 if key[0]=='Wait':
  print('Wait quality max r/D, max dist/D, max error/D^2',max(r['residual']/r['step'] for r in g),max(r['distance']/r['step'] for r in g),max(r['error']/r['step']**2 for r in g))
for key,g in grouped([r for r in raw if r['task'] in ('fresh','frozen','replay') and r['family']=='l1' and r['shape']==1000 and r['n']==2048 and r['sigma']==1e-6 and r['rep']==0 and r['method'] in ('Reset','Wait')],'seed').items():
 print(key,[(r['method'],r['status'],r['events'][0]['iteration'],r['counts']['newton'],r['counts']['search'],r['events'][0]['beta'],r['residual']/r['step']) for r in g])
for key,g in grouped([r for r in raw if r['task']=='probe'],'scale').items():
 print('probe',key, Counter((r['status'],r['family']) for r in g))
for key,g in grouped([r for r in raw if r['task']=='probe' and r['status']=='smooth'],'scale').items():
 print('probe',key,med(r['distance']/r['step'] for r in g),max(r['smooth']/r['step'] for r in g),med(r['distance']/r['star_step'] for r in g),med(r['error']/r['star_step']**2 for r in g))
