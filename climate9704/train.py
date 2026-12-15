"""Temporal JEPA on real PRISM records. Separate from the five satellite models."""
import argparse, copy, math
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

FEATURES = ['ppt','tmean','tmin','tmax','tdmean']
D = 64


def load(root):
    sites = pd.read_csv(root/'sites.csv')
    table = pd.read_csv(root/'monthly.csv').set_index(['patch_id','month'],verify_integrity=True)
    idx = pd.MultiIndex.from_product([sites.patch_id,range(1,13)])
    if (len(sites)!=9704 or not sites.patch_id.is_unique or len(table)!=len(idx)
        or sites.groupby('block').split.nunique().max()!=1
        or sites.split.value_counts().to_dict()!={'train':5822,'val':1941,'test':1941}):
        raise ValueError('Wrong cohort or overlapping blocks')
    x = table.loc[idx,FEATURES].to_numpy(np.float32).reshape(-1,12,len(FEATURES))
    if not np.isfinite(x).all() or (x[:,:,0]<0).any():
        raise ValueError('Invalid climate data')
    x[:,:,0] = np.log1p(x[:,:,0])
    return sites, torch.from_numpy(x)


def block():
    return nn.TransformerEncoderLayer(D,4,dim_feedforward=128,dropout=0,
                        activation='gelu',batch_first=True,norm_first=True)


def select(x, ids):
    return x.gather(1,ids[:,:,None].expand(-1,-1,D))


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(len(FEATURES),D)
        self.pos = nn.Parameter(.1*torch.randn(1,12,D))
        self.layers = nn.Sequential(block(),block(),nn.LayerNorm(D),nn.Linear(D,D))

    def forward(self, x, ids=None):
        x = self.project(x)+self.pos
        return self.layers(x if ids is None else select(x,ids))


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Parameter(.1*torch.randn(1,12,D))
        self.net = nn.Sequential(block(),nn.LayerNorm(D),nn.Linear(D,D))

    def forward(self,z,hidden):
        q = select(self.query.expand(len(z),-1,-1),hidden)
        return self.net(torch.cat((z,q),1))[:,z.shape[1]:]


def vic(z):
    a = z.reshape(-1,D)
    a = a-a.mean(0)
    cov = a.T@a/(len(a)-1)
    diag = cov.diagonal()
    return (1-(diag+1e-4).sqrt()).relu().mean()+.04*(cov.square().sum()-diag.square().sum())/D


def predict(student,teacher,predictor,x,order):
    visible, hidden = order[:,:7],order[:,7:]
    c = student(x,visible)
    with torch.no_grad():
        t = select(teacher(x),hidden)
    pred = predictor(c,hidden)
    return F.smooth_l1_loss(pred,t),c,pred


def train(root,out,epochs=100):
    out.mkdir(exist_ok=False,parents=True)
    torch.manual_seed(42)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    df,x = load(root)
    tr = x[df.split.eq('train').values]
    mu,sd = tr.mean((0,1)),tr.std((0,1))
    tr = (tr-mu)/sd
    val = (x[df.split.eq('val').values]-mu)/sd
    masks = torch.rand(len(val),12).argsort(1)
    student,pred = Encoder(),Predictor()
    teacher = copy.deepcopy(student).requires_grad_(False).eval()
    params = list(student.parameters())+list(pred.parameters())
    opt = torch.optim.AdamW(params,lr=1.5e-4,weight_decay=.05)
    steps = math.ceil(len(tr)/64)
    best = float('inf')
    history = []
    for epoch in range(epochs):
        student.train()
        pred.train()
        sums = np.zeros(2)
        for b,idx in enumerate(torch.randperm(len(tr)).split(64)):
            step = epoch*steps+b
            w = 5*steps
            decay = (step-w)/max(1,epochs*steps-w)
            lr = 1.5e-4*((step+1)/w if step<w else .5*(1+math.cos(math.pi*decay)))
            opt.param_groups[0]['lr']=lr
            order = torch.rand(len(idx),12).argsort(1)
            l,c,p = predict(student,teacher,pred,tr[idx],order)
            loss = l+.5*(vic(c)+vic(p))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                rate = .004*(1-step/(epochs*steps))
                for t,s in zip(teacher.parameters(),student.parameters()):
                    t.lerp_(s,rate)
            sums += np.array([loss.item(),l.item()])*len(idx)
        student.eval()
        pred.eval()
        with torch.no_grad():
            v = sum(len(y)*predict(student,teacher,pred,y,o)[0].item()
                    for y,o in zip(val.split(256),masks.split(256)))/len(val)
        history.append([epoch+1,lr,*(sums/len(tr)),v])
        if v<best or epoch+1==epochs:
            arrays = {f'{name}.{k}':t.numpy() for name,m in
                      [('encoder',student),('predictor',pred),('ema',teacher)]
                      for k,t in m.state_dict().items()}
            for file,write in [('best',v<best),('last',epoch+1==epochs)]:
                if write:
                    np.savez(out/(file+'.npz'),**arrays,mu=mu.numpy(),sd=sd.numpy(),
                             epoch=epoch+1,features=np.array(FEATURES))
            best = min(v,best)
        pd.DataFrame(history,columns=['epoch','lr','loss','prediction','val_prediction']).to_csv(
            out/'history.csv',index=False)
        print(epoch+1, round(v,6),round(best,6),flush=True)


def encode(root,model):
    torch.set_num_threads(2)
    df,x=load(root)
    encoder=Encoder().eval()
    with np.load(model,allow_pickle=False) as z:
        if list(z['features'])!=FEATURES:
            raise ValueError('Unexpected input order')
        encoder.load_state_dict({k:torch.from_numpy(z['encoder.'+k]) for k in encoder.state_dict()})
        x = (x-torch.from_numpy(z['mu']))/torch.from_numpy(z['sd'])
    with torch.no_grad():
        h = torch.cat([encoder(a).mean(1) for a in x.split(256)]).numpy()
    return df,h


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--epochs',type=int,default=100)
    args=parser.parse_args()
    train(args.root,args.out,args.epochs)
