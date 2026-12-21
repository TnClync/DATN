import json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
O=Path('Kaggle/outputs')
z=np.load('Kaggle/cache_prepped/prepped_Books_Electronics_m0.npz')
users=z['eval_users']; tr_off,va_off=z['tr_off'],z['va_off']
hist=np.array([int(tr_off[u+1]-tr_off[u])+int(va_off[u+1]-va_off[u]) for u in users],dtype=np.int32)
hl_val=hist; hl_test=hist
sas_val=np.nan_to_num(np.asarray(np.load(O/'sasrec_clean_val_scores_fp16.npy',mmap_mode='r'),dtype=np.float32))
als_val=np.nan_to_num(np.asarray(np.load(O/'als_clean_val_scores_fp16.npy',mmap_mode='r'),dtype=np.float32))
sas_test=np.nan_to_num(np.asarray(np.load(O/'sasrec_clean_test_scores_fp16.npy',mmap_mode='r'),dtype=np.float32))
als_test=np.nan_to_num(np.asarray(np.load(O/'als_clean_test_scores_fp16.npy',mmap_mode='r'),dtype=np.float32))
KS=(5,10,20); SEED=42; B=2000
rng=np.random.default_rng(2026)

def rank_metrics(ranks):
    ranks=np.asarray(ranks,dtype=np.float64); out={'n':int(len(ranks))}
    for k in KS:
        hit=ranks<k; out[f'hit@{k}']=float(hit.mean()); out[f'ndcg@{k}']=float(((1.0/np.log2(ranks+2.0))*hit).mean())
    out['mrr']=float((1.0/(ranks+1.0)).mean()); return out

def norm_rows(x,mode):
    if mode=='zscore': return (x-x.mean(1,keepdims=True))/np.maximum(x.std(1,keepdims=True),1e-6)
    if mode=='rank': return np.argsort(np.argsort(x,axis=1),axis=1).astype(np.float32)/max(1,x.shape[1]-1)
    if mode=='rrf60': return 1.0/(61.0+np.argsort(np.argsort(-x,axis=1),axis=1).astype(np.float32))
    raise ValueError(mode)

def rich_feats(sb,ab,h_len):
    sz,az=norm_rows(sb,'zscore'),norm_rows(ab,'zscore')
    sr,ar=norm_rows(sb,'rank'),norm_rows(ab,'rank')
    rs,ra=norm_rows(sb,'rrf60'),norm_rows(ab,'rrf60')
    h_feat=np.broadcast_to(np.log1p(np.maximum(h_len,0))[:,None,None].astype(np.float32), sb.shape+(1,))
    gap=(sr-ar)[...,None]; prod=(sr*ar)[...,None]
    return np.concatenate([sz[...,None],az[...,None],sr[...,None],ar[...,None],rs[...,None],ra[...,None],gap,prod,h_feat],axis=-1)

def bootstrap(ranks):
    hr=(ranks<10).astype(np.float32); nd=(hr/np.log2(ranks.astype(np.float32)+2.0)).astype(np.float32)
    bh=np.empty(B); bn=np.empty(B); n=len(ranks)
    for i in range(B):
        idx=rng.integers(0,n,size=n); bh[i]=hr[idx].mean(); bn[i]=nd[idx].mean()
    def ci(x): lo,hi=np.quantile(x,[0.025,0.975]); return [float(lo),float(hi)]
    return {'hit@10_ci95':ci(bh),'ndcg@10_ci95':ci(bn)}

results={}
# listwise
dev=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
torch.manual_seed(SEED)
list_mlp=nn.Sequential(nn.Linear(9,64),nn.GELU(),nn.Dropout(0.1),nn.Linear(64,1)).to(dev)
opt=torch.optim.AdamW(list_mlp.parameters(),lr=1e-3,weight_decay=1e-4)
idx=np.arange(sas_val.shape[0]); targets=torch.zeros(512,device=dev,dtype=torch.long)
for ep in range(1,11):
    np.random.default_rng(SEED+ep).shuffle(idx); list_mlp.train()
    for s in range(0,len(idx),512):
        sub=idx[s:s+512]
        x=torch.from_numpy(rich_feats(sas_val[sub],als_val[sub],hl_val[sub])).to(dev)
        logits=list_mlp(x).squeeze(-1); loss=F.cross_entropy(logits,targets[:len(sub)])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    print('listwise ep',ep,flush=True)
torch.save(list_mlp.state_dict(), O/'listwise_mlp_10ep_clean.pt')
list_mlp.eval(); ranks=np.empty(sas_test.shape[0],dtype=np.int16)
with torch.inference_mode():
    for s in range(0,sas_test.shape[0],8192):
        e=min(sas_test.shape[0],s+8192)
        x=torch.from_numpy(rich_feats(sas_test[s:e],als_test[s:e],hl_test[s:e])).to(dev)
        sc=list_mlp(x).squeeze(-1).cpu().numpy(); ranks[s:e]=(sc[:,1:]>sc[:,:1]).sum(1).astype(np.int16)
m=rank_metrics(ranks); m.update(bootstrap(ranks)); results['listwise_mlp_10ep_clean_fullval']=m
print('listwise',m['hit@10'],m['ndcg@10'],m['ndcg@10_ci95'],flush=True)

# lgbm
try:
    import lightgbm as lgb
    # train on full val in chunks by sampling manageable set? full 2.4M*101*9 is big.
    # use 200k val sample stratified by index for practicality
    sel=np.random.default_rng(SEED).choice(sas_val.shape[0], size=200000, replace=False)
    Xv=rich_feats(sas_val[sel],als_val[sel],hl_val[sel]).reshape(-1,9)
    yv=np.tile(np.concatenate([[1],np.zeros(sas_val.shape[1]-1,dtype=np.int32)]), len(sel))
    ranker=lgb.LGBMRanker(n_estimators=120,learning_rate=0.05,num_leaves=31,random_state=SEED,n_jobs=-1)
    ranker.fit(Xv,yv,group=[sas_val.shape[1]]*len(sel))
    ranker.booster_.save_model(str(O/'lgbm_reranker_clean.txt'))
    ranks=np.empty(sas_test.shape[0],dtype=np.int16)
    for s in range(0,sas_test.shape[0],2048):
        e=min(sas_test.shape[0],s+2048)
        fb=rich_feats(sas_test[s:e],als_test[s:e],hl_test[s:e])
        sc=ranker.predict(fb.reshape(-1,9)).reshape(fb.shape[0],fb.shape[1])
        ranks[s:e]=(sc[:,1:]>sc[:,:1]).sum(1).astype(np.int16)
    m=rank_metrics(ranks); m.update(bootstrap(ranks)); results['lgbm_reranker_clean_200kval']=m
    print('lgbm',m['hit@10'],m['ndcg@10'],m['ndcg@10_ci95'],flush=True)
except Exception as e:
    print('lgbm err',e,flush=True)

(O/'extra_rerankers_clean_saved.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
print('saved',flush=True)
