import argparse,csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
 p=argparse.ArgumentParser();p.add_argument('--results',default='results');a=p.parse_args();d=Path(a.results);j=json.loads((d/'summary.json').read_text());runs=j['runs'];colors=['#64748b','#0284c7','#0f766e'];names=['ce','ls','maxsup'];summary=[]
 expected={(s,m) for s in j['config']['seeds'] for m in names}
 if {(r['seed'],r['method']) for r in runs}!=expected: raise ValueError('Incomplete comparison: finish all planned runs first')
 for method in names:
  rr=[r for r in runs if r['method']==method];row={'method':method,'runs':len(rr)}
  for key in ['accuracy','nll','ece','wrong_confidence','high_confidence_error_rate','training_and_validation_seconds']:
   vals=[r[key] for r in rr if r[key] is not None];row[key+'_mean']=float(np.mean(vals)) if vals else None;row[key+'_sd']=float(np.std(vals,ddof=1)) if len(vals)>1 else None
  summary.append(row)
 (d/'aggregate.json').write_text(json.dumps(summary,indent=2))
 with (d/'aggregate.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=summary[0]);w.writeheader();w.writerows(summary)
 fig,axes=plt.subplots(1,3,figsize=(12,3.5))
 for ax,key,title in zip(axes,['accuracy','ece','wrong_confidence'],['Accuracy (higher is better)','Calibration error (lower is better)','Confidence when wrong (lower is better)']):
  vals=[r[key+'_mean'] if r[key+'_mean'] is not None else np.nan for r in summary];err=[r[key+'_sd'] or 0 for r in summary]
  ax.bar(['CE','Label smoothing','MaxSup'],vals,yerr=err,color=colors,capsize=4);ax.set_title(title,fontsize=10);ax.tick_params(axis='x',labelsize=8);ax.set_ylim(0,1);ax.spines[['top','right']].set_visible(False)
 fig.tight_layout();fig.savefig(d/'comparison.png',dpi=180);plt.close(fig)
 fig,ax=plt.subplots(figsize=(5,4));ax.plot([0,1],[0,1],'--',color='gray',label='Perfect calibration')
 for m,c in zip(names,colors):
  bins=[b for r in runs if r['method']==m for b in r['bins']];xx=[];yy=[]
  for i in range(15):
   bb=[r['bins'][i] for r in runs if r['method']==m and r['bins'][i]['n']];n=sum(b['n'] for b in bb)
   if n:xx.append(sum(b['confidence']*b['n'] for b in bb)/n);yy.append(sum(b['accuracy']*b['n'] for b in bb)/n)
  ax.plot(xx,yy,'o-',label=m,color=c)
 ax.set(xlabel='Mean confidence',ylabel='Observed accuracy',xlim=(0,1),ylim=(0,1));ax.legend();fig.tight_layout();fig.savefig(d/'calibration.png',dpi=180);plt.close(fig)
 if (d/'curves.csv').exists():
  rows=list(csv.DictReader((d/'curves.csv').open()));fig,ax=plt.subplots(figsize=(6,4))
  for m,c in zip(names,colors):
   epochs=sorted({int(r['epoch']) for r in rows if r['method']==m});v=[np.mean([float(r['val_accuracy']) for r in rows if r['method']==m and int(r['epoch'])==e]) for e in epochs];ax.plot(epochs,v,label=m,color=c)
  ax.set(xlabel='Epoch',ylabel='Mean validation accuracy');ax.legend();fig.tight_layout();fig.savefig(d/'learning_curves.png',dpi=180);plt.close(fig)
 print('Created aggregate metrics and figures from measured results')
if __name__=='__main__':main()
