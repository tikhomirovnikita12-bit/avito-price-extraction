# %% Environment
import os, json, time, random, gc
from pathlib import Path
os.environ.update(TOKENIZERS_PARALLELISM='false', HF_HUB_DISABLE_TELEMETRY='1',
                  HF_HUB_DISABLE_XET='1', WANDB_DISABLED='true', USE_TF='0', USE_FLAX='0')
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

assert torch.cuda.is_available(), 'Select a GPU accelerator'
print('GPU',torch.cuda.get_device_name(),flush=True)
df=pd.read_csv(next(Path('/kaggle/input').rglob('windows.csv')),keep_default_na=False)
print(df.split.value_counts(),flush=True)
assert df.split.unique().tolist()==['train','val','test']
n=int((df.split=='train').sum())
# %% Train on marked price spans. No validation labels used for fitting.
def fit(model_id, seed, batch, lr, epochs, tag):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    start=time.monotonic()
    tk=AutoTokenizer.from_pretrained(model_id,trust_remote_code=False)
    model=AutoModelForSequenceClassification.from_pretrained(model_id,num_labels=2,trust_remote_code=False).cuda()
    features=tk(df.text.tolist(),truncation=True,max_length=160,padding='max_length',return_tensors='pt')
    dataset=TensorDataset(features['input_ids'],features['attention_mask'],torch.tensor(df.label.to_numpy(),dtype=torch.long))
    train=DataLoader(torch.utils.data.Subset(dataset,range(n)),batch_size=batch,shuffle=True,pin_memory=True)
    valid=DataLoader(torch.utils.data.Subset(dataset,range(n,len(df))),batch_size=batch*2,shuffle=False,pin_memory=True)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01)
    steps=len(train)*epochs
    sched=get_linear_schedule_with_warmup(opt,int(steps*.09),steps)
    scaler=torch.amp.GradScaler('cuda')
    preds=[]
    for epoch in range(epochs):
        model.train()
        losses=[]
        for x,m,y in train:
            length=int(m.sum(1).max())
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                loss=model(input_ids=x[:,:length].cuda(),attention_mask=m[:,:length].cuda(),labels=y.cuda()).loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(float(loss.detach()))
        model.eval()
        scores=[]
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
            for x,m,_ in valid:
                length=int(m.sum(1).max())
                logits=model(input_ids=x[:,:length].cuda(),attention_mask=m[:,:length].cuda()).logits
                scores.extend(logits.float().softmax(-1)[:,1].cpu().numpy())
        preds.append(scores)
        np.save(tag+'.npy',np.array(preds,dtype='float32'))
        print(tag,epoch+1,round(np.mean(losses),5),int(time.monotonic()-start),'sec',flush=True)

# %% Two independent initializations
for seed in [42,137]:
    fit('cointegrated/rubert-tiny2',seed,64,5e-5,4,'tiny_'+str(seed))
    gc.collect()
    torch.cuda.empty_cache()
print('Done',flush=True)
