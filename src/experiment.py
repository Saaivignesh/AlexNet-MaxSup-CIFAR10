"""Independent small-scale AlexNet / MaxSup comparison. See README for attribution."""
import argparse, copy, csv, json, os, platform, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR10
from torchvision import transforms

class SmallAlexNet(nn.Module):
    """Five convolution layers, ReLU, pooling and dropout; adapted for 32px images."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(64,96,3,padding=1),nn.ReLU(),nn.Conv2d(96,96,3,padding=1),nn.ReLU(),
            nn.Conv2d(96,64,3,padding=1),nn.ReLU(),nn.MaxPool2d(2))
        self.classifier = nn.Sequential(nn.Flatten(),nn.Dropout(.5),nn.Linear(64*4*4,256),
            nn.ReLU(),nn.Dropout(.5),nn.Linear(256,128),nn.ReLU(),nn.Linear(128,10))
    def forward(self,x): return self.classifier(self.features(x))

def objective(z,y,method,alpha=.1):
    ce=F.cross_entropy(z,y)
    if method=='ce': return ce
    if method=='ls': return F.cross_entropy(z,y,label_smoothing=alpha)
    if method=='maxsup': return ce + alpha*(z.max(dim=1).values-z.mean(dim=1)).mean()
    raise ValueError(method)

def metrics(z,y):
    z=np.asarray(z,dtype=np.float64); y=np.asarray(y)
    shifted=z-z.max(axis=1,keepdims=True); p=np.exp(shifted); p/=p.sum(axis=1,keepdims=True)
    pred=p.argmax(1); conf=p.max(1); correct=pred==y; ece=0.; bins=[]
    for i in range(15):
        mask=(conf>=i/15)&((conf<(i+1)/15) if i<14 else (conf<=1))
        n=int(mask.sum()); acc=float(correct[mask].mean()) if n else None; c=float(conf[mask].mean()) if n else None
        if n: ece+=n/len(y)*abs(acc-c)
        bins.append({'n':n,'accuracy':acc,'confidence':c})
    return {'accuracy':float(correct.mean()),'nll':float((-shifted[np.arange(len(y)),y]+np.log(np.exp(shifted).sum(1))).mean()),
       'ece':float(ece),'wrong_confidence':float(conf[~correct].mean()) if (~correct).any() else None,
       'high_confidence_error_rate':float(((~correct)&(conf>=.9)).mean()),'errors':int((~correct).sum()),'bins':bins}

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False

def split_indices(targets,train_size,val_size):
    if train_size>45000 or val_size>5000 or min(train_size,val_size)<10: raise ValueError('Invalid split sizes')
    rng=np.random.default_rng(2026); train=[]; val=[]
    for k in range(10):
        idx=np.flatnonzero(np.asarray(targets)==k); rng.shuffle(idx)
        train.extend(idx[500:500+train_size//10]); val.extend(idx[:val_size//10])
    return np.array(train),np.array(val)

@torch.no_grad()
def evaluate(model,loader,device):
    model.eval(); zz=[]; yy=[]
    for x,y in loader: zz.append(model(x.to(device)).cpu().numpy()); yy.append(y.numpy())
    return np.concatenate(zz),np.concatenate(yy)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--epochs',type=int,default=20); p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]); p.add_argument('--alpha',type=float,default=.1)
    p.add_argument('--train-size',type=int,default=45000);p.add_argument('--val-size',type=int,default=5000);p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--data',default='data');p.add_argument('--out',default='results');p.add_argument('--smoke',action='store_true');a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True); torch.set_num_threads(min(4,os.cpu_count() or 1))
    if a.smoke:
        seed_all(0);m=SmallAlexNet();x=torch.randn(4,3,32,32);y=torch.tensor([0,1,2,3])
        for method in ['ce','ls','maxsup']:
            m.zero_grad();l=objective(m(x),y,method);assert torch.isfinite(l);l.backward()
        z=torch.tensor([[2.,0.,-1.],[0.,3.,1.]])
        y=torch.tensor([0,0]);ce=objective(z,y,'ce');ms=objective(z,y,'maxsup')
        assert ms>=ce
        assert torch.allclose(objective(z+7,y,'maxsup'),ms,atol=1e-6)
        assert torch.allclose(objective(z,y,'maxsup',0),ce)
        assert torch.allclose(objective(z[:1],y[:1],'ls'),objective(z[:1],y[:1],'maxsup'),atol=1e-6)
        assert metrics([[5,0],[0,5]],[0,1])['accuracy']==1
        print('PASS: forward/backward, loss identities, shift invariance and metrics');return
    if a.epochs<1 or len(set(a.seeds))!=len(a.seeds): raise ValueError('Positive epochs and distinct seeds required')
    if (out/'summary.json').exists(): raise FileExistsError('Use a fresh --out directory to preserve prior results')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    norm=transforms.Normalize((.4914,.4822,.4465),(.247,.243,.261))
    train_tf=transforms.Compose([transforms.RandomCrop(32,padding=4),transforms.RandomHorizontalFlip(),transforms.ToTensor(),norm])
    eval_tf=transforms.Compose([transforms.ToTensor(),norm])
    train_ds=CIFAR10(a.data,train=True,download=True,transform=train_tf);val_ds=CIFAR10(a.data,train=True,download=True,transform=eval_tf)
    test_ds=CIFAR10(a.data,train=False,download=True,transform=eval_tf)
    ti,vi=split_indices(train_ds.targets,a.train_size,a.val_size);np.savez(out/'split_indices.npz',train=ti,val=vi)
    vl=DataLoader(Subset(val_ds,vi.tolist()),batch_size=256,shuffle=False,num_workers=0);tl=DataLoader(test_ds,batch_size=256,shuffle=False,num_workers=0)
    config=vars(a)|{'actual_train_size':len(ti),'actual_val_size':len(vi),'test_size':len(test_ds),'device':str(device),'hardware':torch.cuda.get_device_name(0) if device.type=='cuda' else platform.processor() or platform.machine(),'torch':torch.__version__,'numpy':np.__version__,'python':platform.python_version(),'lr':.01,'momentum':.9,'weight_decay':.0005,'split_seed':2026}
    (out/'config.json').write_text(json.dumps(config,indent=2));runs=[];curves=[]
    for seed in a.seeds:
        for method in ['ce','ls','maxsup']:
            seed_all(seed);model=SmallAlexNet().to(device);g=torch.Generator().manual_seed(seed)
            loader=DataLoader(Subset(train_ds,ti.tolist()),batch_size=a.batch_size,shuffle=True,generator=g,num_workers=0)
            opt=torch.optim.SGD(model.parameters(),lr=.01,momentum=.9,weight_decay=.0005);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.epochs)
            best=float('inf');best_state=None;best_epoch=0
            if device.type=='cuda':torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            start=time.perf_counter()
            for epoch in range(a.epochs):
                model.train();loss_sum=0.;count=0
                for x,y in loader:
                    x=x.to(device);y=y.to(device);opt.zero_grad(set_to_none=True);loss=objective(model(x),y,method,a.alpha);loss.backward();opt.step();loss_sum+=loss.item()*len(y);count+=len(y)
                sched.step();z,y=evaluate(model,vl,device);v=metrics(z,y)
                curves.append({'seed':seed,'method':method,'epoch':epoch+1,'train_objective':loss_sum/count,'val_nll':v['nll'],'val_accuracy':v['accuracy']})
                if v['nll']<best:best=v['nll'];best_epoch=epoch+1;best_state=copy.deepcopy(model.state_dict())
                print(seed,method,epoch+1,'val accuracy',round(v['accuracy'],4),flush=True)
            if device.type=='cuda':torch.cuda.synchronize()
            seconds=time.perf_counter()-start;memory=torch.cuda.max_memory_allocated()/1024**2 if device.type=='cuda' else None
            model.load_state_dict(best_state);torch.save(best_state,out/f'{method}_{seed}.pt')
            z,y=evaluate(model,tl,device);np.savez_compressed(out/f'{method}_{seed}_predictions.npz',logits=z,labels=y)
            runs.append({'seed':seed,'method':method,'selected_epoch':best_epoch,'training_and_validation_seconds':seconds,'peak_gpu_mb':memory,'parameters':sum(p.numel() for p in model.parameters()),**metrics(z,y)})
            (out/'summary.json').write_text(json.dumps({'config':config,'runs':runs},indent=2))
    with (out/'curves.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=curves[0].keys());w.writeheader();w.writerows(curves)
    print('Saved measured results to',out)
if __name__=='__main__':main()
