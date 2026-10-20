import json
from pathlib import Path

SOURCE=Path('/home/alihamdi/.hermes/profiles/research-paper/attachments/egg-zu.ipynb')
TARGET=Path(__file__).with_name('egg-zu-full-kaggle.ipynb')
n=json.loads(SOURCE.read_text())
for c in n['cells']:
    if c['cell_type']=='code':
        c['execution_count']=None; c['outputs']=[]
        c['metadata']={}
    else: c['metadata']={}
n['metadata'].pop('papermill',None)
n['metadata'].pop('kaggle',None)
n['cells'][0]['source']=[s+'\n' for s in '''# ZuCo sentence retrieval: exploratory full run

This is a NEW notebook based on `egg-zu.ipynb`. It preserves the source notebook and clears all prior outputs to avoid representing archived results as new runs. It performs the same ZuCo 1 SR / ZuCo 2 NR data gates, then trains and evaluates **separately within each domain**. It does not claim SR→NR transfer, task-matched datasets, faithful ETER/Brain-CLIPLM reproduction, or paper-ready evidence. Three comparison paths are (i) external pretrained BENDR encoder transfer, (ii) ETER-style proxy, and (iii) Brain-CLIPLM-style anchor proxy. The proposed gate additionally receives train-only masked-patch self-supervision. All baselines use the same frozen sentence text embeddings, candidate pool and primary retrieval evaluation. There are no ablation experiments.

**Preflight / blockers:** Kaggle dataset uploads have `Unknown` license and no official-source mapping; 105 row identities are assumed from the published electrode list and probed, not proven. BENDR uses an approximate montage projection and zero SCALE: it is *not* the original BENDR preprocessing. Inference that EEG conveys semantics requires negative controls, not just retrieval scores. Set Kaggle accelerator to GPU T4x2 and Internet on (the supplied saved run used accelerator `none`). Code below uses one GPU; T4x2 allocation is not automatic parallel training. If any required dependency/input fails, Run All stops rather than fabricating results.

Sources: https://doi.org/10.1038/sdata.2018.291 ; https://osf.io/2urht/overview ; https://arxiv.org/html/2408.04679v1 ; https://doi.org/10.3389/fnins.2026.1899770 ; https://doi.org/10.3389/fnhum.2021.653659 ; https://arxiv.org/html/2312.09430v1'''.splitlines()]

def md(text):
    n['cells'].append({'cell_type':'markdown','metadata':{},'source':text.strip().splitlines(keepends=True)})
def code(text):
    n['cells'].append({'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':text.strip().splitlines(keepends=True)})
# Remove obsolete closing note; previous construction cells remain, but outputs are cleared.
n['cells']=n['cells'][:-1]
# The preceding blueprint is retained, while the real Hub-backed BENDR path is implemented below.
old=''.join(n['cells'][-1]['source'])
old=old.replace('BENDR BLOCKED: no verified official checkpoint path; no fake random pretrained encoder created',
                'BENDR blueprint is uninstantiated here; the pretrained transfer path is implemented in section 5')
n['cells'][-1]['source']=old.splitlines(keepends=True)
# Scope statements in the inherited architecture section refer to that section only.
for c in n['cells']:
    if c['cell_type']=='markdown' and '## 3. Proposed architecture' in ''.join(c['source']):
        text=''.join(c['source']).replace('No forward passes, optimizer, loss, checkpoint fitting, retrieval ranking, or metrics are executed.',
            'This section only defines architecture blueprints; actual fitting and evaluation follow in sections 4–7.')
        c['source']=text.splitlines(keepends=True)
md('''## 4. Hosted runtime gates and frozen sentence representations

This exploratory setting is one seed and eight supervised epochs per model and domain, with two proposed-encoder SSL epochs. These are **provisional budgets**, not author-approved publication settings. `RUN_MODE="full"` runs all four model paths for SR and NR. `RUN_MODE="preflight"` stops before fitting but after preprocessing/model dependency checks. GPU is required for full mode. No result from the attached saved run is reused as a measured result of this version.''')
code('''# Runtime selection and dependencies; do not change installed PyTorch
import sys, subprocess, importlib, time, os, random, csv
EXP={"run_mode":"full", "epochs":8,"ssl_epochs":2,"seed":42,"batch_size":32,
     "lr":3e-4,"ssl_lr":3e-4,"candidate_count":20,"dim":128,
     "domain_order":["1.0","2.0"],"text_model":"sentence-transformers/all-MiniLM-L6-v2",
     "bendr_repo":"braindecode/braindecode-bendr","train_seed_count":1}

if EXP["run_mode"] not in {"preflight","full"}: raise ValueError("Invalid run_mode")
if not CFG["run_extraction"] or not CFG["build_architectures"]:
    raise ValueError("Run All requires the data extraction and model sections active")
if not Path(out/"prepared_manifest.csv").is_file():
    raise FileNotFoundError("Data extraction stage did not produce a manifest")
try:
    import transformers
except ImportError:
    subprocess.run([sys.executable,"-m","pip","install","transformers==4.46.3"],check=True)
    importlib.invalidate_caches()
    import transformers
try:
    import braindecode
except ImportError:
    # Resolve Braindecode's complete dependency tree; --no-deps breaks its BIOT import chain
    # (linear-attention-transformer -> local-attention/linformer). Constrain Kaggle's CUDA stack.
    import importlib.metadata as metadata
    import importlib.util
    if not importlib.util.find_spec("torchaudio"):
        raise RuntimeError("Kaggle runtime must include torchaudio matching its installed PyTorch")
    constraints=out/"runtime_constraints.txt"
    constraints.write_text(
        f"torch=={torch.__version__}\\n"
        f"torchaudio=={metadata.version('torchaudio')}\\n",encoding="utf-8")
    subprocess.run([sys.executable,"-m","pip","install","--upgrade-strategy","only-if-needed",
        "--constraint",str(constraints),"braindecode[hub]==1.5.1"],check=True)
    importlib.invalidate_caches()
    braindecode=importlib.import_module("braindecode")
from transformers import AutoTokenizer, AutoModel
from braindecode.models import BENDR
import mne
print("torch",torch.__version__,"transformers",transformers.__version__,"braindecode",braindecode.__version__,"mne",mne.__version__)
print("CUDA devices:",torch.cuda.device_count(),[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
if EXP["run_mode"]=="full" and not torch.cuda.is_available():
    raise RuntimeError("Enable GPU in Kaggle Settings before the full run; the supplied saved notebook ran with accelerator none")
DEVICE=torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
random.seed(EXP["seed"]); np.random.seed(EXP["seed"]); torch.manual_seed(EXP["seed"])
if torch.cuda.is_available(): torch.cuda.manual_seed_all(EXP["seed"])
run_dir=out/"exploratory_full_v1"; run_dir.mkdir(exist_ok=True)
print("Workload:",[(v,int((prepared_df.version==v).sum()),EXP["epochs"],EXP["seed"]) for v in EXP["domain_order"]])
''')
code('''# Frozen text target embeddings; fail if model download is unavailable
from transformers import AutoTokenizer, AutoModel
text_tokenizer=AutoTokenizer.from_pretrained(EXP["text_model"])
text_backbone=AutoModel.from_pretrained(EXP["text_model"]).to(DEVICE).eval()
for p in text_backbone.parameters(): p.requires_grad_(False)
all_texts=sorted(set(prepared_df.text))
text_vectors={}
with torch.no_grad():
    for start in range(0,len(all_texts),64):
        strings=all_texts[start:start+64]
        toks=text_tokenizer(strings,padding=True,truncation=True,max_length=256,return_tensors="pt")
        toks={k:v.to(DEVICE) for k,v in toks.items()}
        hidden=text_backbone(**toks).last_hidden_state
        mask=toks["attention_mask"].unsqueeze(-1)
        vectors=F.normalize((hidden*mask).sum(1)/mask.sum(1).clamp_min(1),dim=-1).cpu()
        for s,v in zip(strings,vectors): text_vectors[s]=v
if not text_vectors or len(text_vectors)!=len(all_texts): raise RuntimeError("Missing frozen text vectors")
TEXT_DIM=len(next(iter(text_vectors.values())))
print("Frozen text target dimensionality:",TEXT_DIM,"unique sentences:",len(text_vectors))
del text_backbone
if torch.cuda.is_available(): torch.cuda.empty_cache()
''')
md('''## 5. BENDR pretrained transfer: explicit montage assumption

The 105 row labels below are copied **in order** from a published ZuCo EEG-to-text appendix (https://arxiv.org/html/2312.09430v1). That does **not independently establish that these Kaggle arrays use precisely this order**. A last-row Cz zero-check and channel montage check reject blatant mismatches; passing them is not proof of full channel correspondence. The source publication must be reconciled with Kaggle mirror metadata for publication. Pretrained weights are loaded only from `braindecode/braindecode-bendr`; failure is fatal to the four-model grid. The SCALE channel is zero (documented approximation).''')
code('''# Build a single 104-to-19 geometric projection matrix from electrode coordinates
NAMES=("E2 E3 E4 E5 E6 E7 E9 E10 E11 E12 E13 E15 E16 E18 E19 E20 E22 E23 E24 "
       "E26 E27 E28 E29 E30 E31 E33 E34 E35 E36 E37 E38 E39 E40 E41 E42 E43 E44 E45 E46 E47 "
       "E50 E51 E52 E53 E54 E55 E57 E58 E59 E60 E61 E62 E64 E65 E66 E67 E69 E70 E71 E72 E74 E75 "
       "E76 E77 E78 E79 E80 E82 E83 E84 E85 E86 E87 E89 E90 E91 E92 E93 E95 E96 E97 E98 E100 "
       "E101 E102 E103 E104 E105 E106 E108 E109 E110 E111 E112 E114 E115 E116 E117 E118 E120 E121 E122 E123 E124").split()
TARGET_19="FP1 FP2 F7 F3 FZ F4 F8 T7 C3 CZ C4 T8 T5 P3 PZ P4 T6 O1 O2".split()
if len(NAMES)!=104 or CHANNELS!=105: raise ValueError("Published 104+CZ map does not match mounted data")
for version in EXP["domain_order"]:
    raw_probe=np.load(prepared_df.loc[prepared_df.version==version].iloc[0].signal_path,allow_pickle=False)
    cz_max=float(np.max(np.abs(raw_probe[-1])))
    other_med=float(np.median(np.max(np.abs(raw_probe[:-1]),axis=1)))
    print("Provisional Cz last-row check:",version,cz_max,"other channel median max:",other_med)
    if cz_max > max(1e-5,other_med*0.01):
        raise ValueError(f"Last channel is not near-zero Cz in {version}; cannot assume published row order for BENDR")
cap=mne.channels.make_standard_montage("GSN-HydroCel-128")
if not set(NAMES).issubset(set(cap.ch_names)):
    raise ValueError("Published EEG names are not covered by EGI cap montage")
info=mne.create_info(NAMES,sfreq=CFG["target_sfreq"],ch_types="eeg")
identity=mne.io.RawArray(np.eye(104,dtype=np.float64),info,verbose=False)
identity.set_montage(cap,on_missing="raise")
std=mne.channels.make_standard_montage("standard_1005")
coords={k.upper():v for k,v in std.get_positions()["ch_pos"].items()}
positions={n:coords[{"T5":"P7","T6":"P8"}.get(n,n)] for n in TARGET_19}
target=mne.channels.make_dig_montage(ch_pos=positions,coord_frame="head")
projected=identity.interpolate_to(target,method="spline")
projected.reorder_channels(TARGET_19)
BENDR_MAP=projected.get_data().astype(np.float32)
if BENDR_MAP.shape!=(19,104) or not np.isfinite(BENDR_MAP).all():
    raise ValueError("Invalid EGI-to-BENDR interpolation")
print("BENDR montage matrix:",BENDR_MAP.shape,"assumption unverified")
''')
code('''# Download/verify official pretrained BENDR; use encoder weights, not random initialization
bendr_full=BENDR.from_pretrained(EXP["bendr_repo"])
if not hasattr(bendr_full,"encoder"):
    raise RuntimeError("BENDR checkpoint API lacks encoder")
BENDR_ENCODER=bendr_full.encoder.to(DEVICE).eval()
for p in BENDR_ENCODER.parameters(): p.requires_grad_(False)
print("Pretrained BENDR encoder available; trainable encoder params:",sum(p.requires_grad for p in BENDR_ENCODER.parameters()))
del bendr_full
if torch.cuda.is_available(): torch.cuda.empty_cache()

def bendr_input(x):
    # x is robust-scaled 105-channel EEG at 128Hz. This is an adapted, not faithful DN3 pipeline.
    y=torch.einsum("nc,bct->bnt",torch.as_tensor(BENDR_MAP,device=x.device),x[:,:104])
    y=F.interpolate(y,size=1000,mode="linear",align_corners=False)
    return torch.cat([y,torch.zeros_like(y[:,:1])],dim=1)
class BENDRTransfer(nn.Module):
    def __init__(self,text_dim):
        super().__init__(); self.head=nn.Linear(512,text_dim)
    def forward(self,x,quality=None):
        with torch.no_grad():
            feat=BENDR_ENCODER(bendr_input(x.permute(0,2,1,3).reshape(x.shape[0],x.shape[2],-1)))
            if feat.ndim!=3 or feat.shape[1]!=512:
                raise ValueError(f"Unexpected BENDR encoder features: {tuple(feat.shape)}")
            feat=feat.mean(-1)
        return F.normalize(self.head(feat),dim=-1)
''')
md('''## 6. Separate domain datasets and training-only SSL

No test EEG is used for model fitting, checkpoint selection, QC scaling or text vocabulary fitting. Supervised retrieval uses a frozen text encoder. For a repeated stimulus, all batch occurrences with that text are positive, not false negatives. Proposed SSL is masked-patch reconstruction of coarse EEG summaries on training rows only. The gate receives patch quality features normalized with **training-domain** statistics. These are new exploratory objectives, not the published ETER/Brain-CLIPLM training algorithms.''')
code('''# Prepare dataset objects and train-only quality scaler per domain
from torch.utils.data import Dataset,DataLoader
class Trials(Dataset):
    def __init__(self,frame,quality_mean,quality_sd,med,sd):
        self.rows=frame.to_dict("records")
        self.q_mean=np.asarray(quality_mean,dtype=np.float32)
        self.q_sd=np.asarray(quality_sd,dtype=np.float32)
        self.med,self.sd=med,sd
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        row=self.rows[i]
        x,q=load_model_input(row,self.med,self.sd,CFG["patches"],patch_n)
        q=(q-torch.from_numpy(self.q_mean))/torch.from_numpy(self.q_sd)
        target=text_vectors[row["text"]]
        return x,q,target,row["stimulus"],row["subject"],row["text"]

def quality_statistics(frame,med,sd):
    qs=[]
    for row in frame.to_dict("records"):
        x,q=load_model_input(row,med,sd,CFG["patches"],patch_n)
        qs.append(q.numpy())
    a=np.concatenate(qs,axis=0)
    return a.mean(0).astype(np.float32),np.maximum(a.std(0),1e-5).astype(np.float32)

def domain_data(version):
    data=prepared_df[prepared_df.version==version]
    parts={s:data[data.split==s].copy() for s in ["train","val","test"]}
    if min(len(f) for f in parts.values())<1: raise ValueError(f"Missing split in {version}")
    if len({r.subject for s,f in parts.items() for r in f.itertuples()})<3: raise ValueError("Too few people")
    for key in ["stimulus","subject"]:
        groups=[set(f[key]) for f in parts.values()]
        if any(groups[i]&groups[j] for i in range(3) for j in range(i+1,3)):
            raise ValueError("Joint subject/stimulus disjointness failure")
    # Fit domain-specific robust amplitude scale from that domain's training rows only.
    samples=[np.load(p,allow_pickle=False)[:,::2] for p in parts["train"].signal_path]
    train=np.concatenate(samples,axis=1)
    med=np.median(train,axis=1).astype(np.float32)
    sd=np.maximum(1.4826*np.median(np.abs(train-med[:,None]),axis=1),1e-6).astype(np.float32)
    (run_dir/version).mkdir(parents=True,exist_ok=True)
    np.savez(run_dir/version/"domain_scaler.npz",median=med,scale=sd)
    q_mean,q_sd=quality_statistics(parts["train"],med,sd)
    return parts,{s:Trials(f,q_mean,q_sd,med,sd) for s,f in parts.items()},(q_mean,q_sd)

def collate(samples):
    x,q,t,stim,subj,text=zip(*samples)
    return torch.stack(x),torch.stack(q),torch.stack(t),list(stim),list(subj),list(text)

def embedding(model,x,q):
    z=model(x,q) if isinstance(model,(ReliabilityEvidenceEncoder,BENDRTransfer)) else model(x)
    if isinstance(z,dict): z=z["embedding"]
    return F.normalize(z,dim=-1)

class TextProjection(nn.Module):
    def __init__(self,base,out_dim):
        super().__init__(); self.base=base; self.head=nn.Linear(EXP["dim"],out_dim)
    def forward(self,x,q=None):
        if isinstance(self.base,ReliabilityEvidenceEncoder):
            d=self.base(x,q); return F.normalize(self.head(d["embedding"]),dim=-1)
        z=self.base(x)
        if isinstance(z,dict): z=z["embedding"]
        return F.normalize(self.head(z),dim=-1)

def make_model(name):
    if name=="proposed": return TextProjection(ReliabilityEvidenceEncoder(CHANNELS),TEXT_DIM).to(DEVICE)
    if name=="eter_proxy": return TextProjection(ETERStyleConformerProxy(CHANNELS),TEXT_DIM).to(DEVICE)
    if name=="anchor_proxy": return TextProjection(BrainCLIPLMStyleAnchorProxy(CHANNELS),TEXT_DIM).to(DEVICE)
    if name=="bendr_pretrained": return BENDRTransfer(TEXT_DIM).to(DEVICE)
    raise KeyError(name)

def encode_model(model,x,q):
    return F.normalize(model(x,q) if isinstance(model,(TextProjection,BENDRTransfer)) else embedding(model,x,q),dim=-1)

def multi_positive_loss(z,t,stim):
    logits=(z@F.normalize(t,dim=-1).T)/0.07
    pos=torch.tensor([[a==b for b in stim] for a in stim],device=logits.device)
    logpos=torch.logsumexp(logits.masked_fill(~pos,-1e4),dim=1)
    return (torch.logsumexp(logits,dim=1)-logpos).mean()

def ssl_warmup(model,train_ds,folder):
    # Only the proposed model's content representation is warmed up.
    base=model.base
    decoder=nn.Linear(EXP["dim"],CHANNELS).to(DEVICE)
    optim=torch.optim.AdamW(list(base.parameters())+list(decoder.parameters()),lr=EXP["ssl_lr"])
    loader=DataLoader(train_ds,batch_size=EXP["batch_size"],shuffle=True,collate_fn=collate,num_workers=0)
    for epoch in range(EXP["ssl_epochs"]):
        base.train(); decoder.train(); losses=[]
        for x,q,_,_,_,_ in loader:
            x=x.to(DEVICE); q=q.to(DEVICE)
            mask=torch.rand((x.shape[0],x.shape[1]),device=DEVICE)<0.25
            # Ensure at least one masked patch for each sentence.
            mask[:,0]=True
            masked=x.masked_fill(mask[:,:,None,None],0)
            h=base.context(base.stem(masked))
            target=x.mean(-1)
            loss=F.smooth_l1_loss(decoder(h)[mask],target[mask])
            optim.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(base.parameters(),1.0);optim.step()
            losses.append(float(loss.detach().cpu()))
        print(folder.name,"ssl",epoch+1,"loss",float(np.mean(losses)))
    del decoder,optim
''')
md('''## 7. Fit models, validation selection and sealed test

The current code tests after checkpoint selection and writes per-example predictions and metrics. Candidate set is built solely from **the same domain's test texts**, and test-only noise is compared with real EEG. Metrics are exploratory: R@1, R@5 and mean reciprocal rank (MRR). A model using a fixed text encoder may exploit textual/corpus priors; the noise diagnostic is necessary but not sufficient to establish neural semantics. This notebook omits ablations as requested.''')
code('''# Checkpointed training and retrieval evaluation
MODEL_NAMES=["proposed","bendr_pretrained","eter_proxy","anchor_proxy"]

def encode_split(model,ds):
    loader=DataLoader(ds,batch_size=EXP["batch_size"],shuffle=False,collate_fn=collate,num_workers=0)
    z=[]; texts=[];subj=[];stim=[];xfull=[];qfull=[]
    model.eval()
    with torch.no_grad():
        for x,q,_,ids,people,sentences in loader:
            zz=encode_model(model,x.to(DEVICE),q.to(DEVICE)).cpu()
            z.append(zz);texts+=sentences;subj+=people;stim+=ids
    return torch.cat(z),texts,subj,stim

def validation_score(model,ds):
    z,texts,subjects,ids=encode_split(model,ds)
    choices=sorted(set(texts)); targets=torch.stack([text_vectors[s] for s in choices])
    scores=z@targets.T
    ix={t:i for i,t in enumerate(choices)}
    return float(np.mean([int(scores[k].argmax().item()==ix[t]) for k,t in enumerate(texts)]))

def fit_one(version,name,ds,part):
    folder=run_dir/version/name;folder.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(EXP["seed"]);random.seed(EXP["seed"]);np.random.seed(EXP["seed"])
    model=make_model(name)
    if name=="proposed": ssl_warmup(model,ds["train"],folder)
    loader=DataLoader(ds["train"],batch_size=EXP["batch_size"],shuffle=True,collate_fn=collate,num_workers=0)
    optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=EXP["lr"],weight_decay=1e-3)
    best=-1.0;log=[]
    for epoch in range(1,EXP["epochs"]+1):
        model.train(); loss_sum=[]
        for x,q,t,ids,_,_ in loader:
            x=x.to(DEVICE);q=q.to(DEVICE);t=t.to(DEVICE)
            z=encode_model(model,x,q)
            loss=multi_positive_loss(z,t,ids)
            if name=="proposed":
                gate=model.base(x,q)["gate"]
                loss=loss+0.01*(gate.mean()-0.5).square()
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step()
            loss_sum.append(float(loss.detach().cpu()))
        val=validation_score(model,ds["val"])
        entry={"epoch":epoch,"train_loss":float(np.mean(loss_sum)),"validation_r1":val}
        log.append(entry)
        (folder/"progress.json").write_text(json.dumps(log,indent=2))
        print(version,name,entry,flush=True)
        if val>best:
            best=val
            torch.save({"model":model.state_dict(),"epoch":epoch,"validation_r1":val},folder/"best.pt")
    ckpt=torch.load(folder/"best.pt",map_location="cpu",weights_only=True)
    model.load_state_dict(ckpt["model"])
    return model,{"best_epoch":ckpt["epoch"],"best_validation_r1":best,"checkpoint":str(folder/"best.pt")}

def test_one(model,ds,version,name,meta):
    subset=ds["test"];z,texts,subjects,stimuli=encode_split(model,subset)
    candidates=sorted(set(texts))
    if len(candidates)<EXP["candidate_count"]: raise ValueError("Not enough domain-specific test sentences")
    # Deterministic 20-way pools: each trial's true text + 19 fixed-seed foils.
    targets={t:text_vectors[t] for t in candidates}
    seed=int(hashlib.sha256(version.encode()).hexdigest()[:8],16)
    rng=random.Random(seed)
    # Test-only distribution-matched Gaussian control; does not use EEG-derived quality.
    generator=torch.Generator().manual_seed(EXP["seed"]+199)
    noise_embeddings=[]
    loader=DataLoader(subset,batch_size=EXP["batch_size"],shuffle=False,collate_fn=collate,num_workers=0)
    model.eval()
    with torch.no_grad():
        for x,q,_,_,_,_ in loader:
            surrogate=torch.randn(x.shape,generator=generator,dtype=x.dtype).to(DEVICE)
            no_signal_quality=torch.zeros_like(q).to(DEVICE)
            noise_embeddings.append(encode_model(model,surrogate,no_signal_quality).cpu())
    z_noise=torch.cat(noise_embeddings)
    outrows=[]
    for i,true_text in enumerate(texts):
        foils=rng.sample([t for t in candidates if t!=true_text],EXP["candidate_count"]-1)
        pool=[true_text]+foils
        target_vec=torch.stack([targets[t] for t in pool])
        sim=z[i]@target_vec.T
        sim_noise=z_noise[i]@target_vec.T
        order=sim.argsort(descending=True).tolist()
        order_noise=sim_noise.argsort(descending=True).tolist()
        rank=order.index(0)+1
        noise_rank=order_noise.index(0)+1
        outrows.append({"version":version,"method":name,"subject":subjects[i],"stimulus":stimuli[i],
                        "rank":rank,"noise_rank":noise_rank,"candidate_count":len(pool),
                        "predicted_text":pool[order[0]],"true_text":true_text})
    # Same candidate pools and foil sampling are shared across model comparisons.
    frame=pd.DataFrame(outrows)
    result={"version":version,"model":name,"r1":float((frame['rank']==1).mean()),
            "r5":float((frame['rank']<=5).mean()),"mrr":float((1/frame['rank']).mean()),
            "noise_r1":float((frame['noise_rank']==1).mean()),
            "n_trials":len(frame),"n_subjects":frame.subject.nunique(),"n_candidates":EXP["candidate_count"],**meta}
    folder=run_dir/version/name
    frame.to_csv(folder/"predictions.csv",index=False)
    (folder/"metrics.json").write_text(json.dumps(result,indent=2))
    return result
''')
code('''# Explicit Run All dispatcher; no silent partial grid
if EXP["run_mode"]=="preflight":
    print("PREFLIGHT ONLY: data and pretrained-model dependencies checked, no fitting")
else:
    records=[]
    for version in EXP["domain_order"]:
        part,ds,qstats=domain_data(version)
        print("DOMAIN",version,"split rows",{s:len(f) for s,f in part.items()},
              "test unique sentences",part["test"].stimulus.nunique())
        if part["test"].text.nunique()<EXP["candidate_count"]:
            raise ValueError("Domain candidate pool too small; full grid not run")
        for name in MODEL_NAMES:
            model,meta=fit_one(version,name,ds,part)
            result=test_one(model,ds,version,name,meta)
            print("TEST",result,flush=True)
            records.append(result)
            pd.DataFrame(records).to_csv(run_dir/"results_partial.csv",index=False)
            del model
            if torch.cuda.is_available():torch.cuda.empty_cache()
    assert len(records)==len(EXP["domain_order"])*len(MODEL_NAMES)
    pd.DataFrame(records).to_csv(run_dir/"results_complete.csv",index=False)
    (run_dir/"run_config.json").write_text(json.dumps({"experiment":EXP,"data_provenance":str(out/"provenance.json"),
        "status":"exploratory complete", "protocol":"Separate SR and NR models; no cross-task comparison"},indent=2))
    print("Completed domain-model rows:",len(records),"/",len(EXP["domain_order"])*len(MODEL_NAMES))
''')
md('''### Reading the output

`results_complete.csv` exists only after every configured method/domain returns. `results_partial.csv` is incomplete. The source notebook's numbers remain archived outputs, **not** results of this run. `best.pt` contains fitted weights; `progress.json` and `predictions.csv` provide run lineage. All settings are provisional, there is one seed, and the BENDR interpolation/channel order are assumptions. Do not claim a robust new method or a 7–9 novelty rating from these scores. Inspect noise controls and independent subject-level variability before scientific interpretation.''')
TARGET.write_text(json.dumps(n,ensure_ascii=False,indent=1)+'\n')
print(TARGET,len(n['cells']))
