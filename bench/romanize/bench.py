import sys,subprocess
from pythainlp.transliterate import romanize
S=sys.argv[1] if len(sys.argv)>1 else 'bench/romanize'
for name in ['words','provinces']:
  rows=[l.rstrip('\n').split('\t') for l in open(f'{S}/{name}.tsv') if l.strip()]
  th=[r[0] for r in rows];gold=[r[1] for r in rows]
  ours=subprocess.run(['./target/release/thai-nlp','romanize','-'],input='\n'.join(th),capture_output=True,text=True).stdout.split('\n')
  ours=[o.replace(' ','') for o in ours[:len(th)]]
  py=[romanize(t,engine='royin').replace(' ','') for t in th]
  a=sum(o==g for o,g in zip(ours,gold));b=sum(p==g for p,g in zip(py,gold))
  print(f'{name}: n={len(th)} thai-nlp {a/len(th):.1%}  pythainlp-royin {b/len(th):.1%}')
  if len(sys.argv)>2:
    for t,o,g,p in zip(th,ours,gold,py):
      if o!=g: print('  ',t,o,'gold',g,'py',p)
