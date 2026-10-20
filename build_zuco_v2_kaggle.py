import json
import runpy
from pathlib import Path

ROOT = Path(__file__).parent
runpy.run_path(str(ROOT / "build_full_kaggle.py"), run_name="__main__")
BASE = ROOT / "egg-zu-full-kaggle.ipynb"
TARGET = ROOT / "egg-zu-v2-full-kaggle.ipynb"
notebook = json.loads(BASE.read_text(encoding="utf-8"))


def text_of(cell):
    return "".join(cell.get("source", []))


def set_text(cell, text):
    cell["source"] = text.strip().splitlines(keepends=True)


def markdown(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip().splitlines(keepends=True)}

# The confidence gate returns its pre-sigmoid logits so synthetic corruption labels
# supervise the gate directly; this does not change baseline implementations.
for cell in notebook["cells"]:
    source = text_of(cell)
    if cell["cell_type"] == "code" and "class ReliabilityEvidenceEncoder" in source:
        old = '''        w = self.gate(torch.cat([h,quality],dim=-1)).sigmoid()
        z = F.normalize((w*h).sum(1)/(w.sum(1)+1e-6),dim=-1)
        return {"embedding":z, "gate":w.squeeze(-1)}'''
        new = '''        gate_logits = self.gate(torch.cat([h,quality],dim=-1)).squeeze(-1)
        w = gate_logits.sigmoid()
        z = F.normalize((w.unsqueeze(-1)*h).sum(1)/(w.sum(1,keepdim=True)+1e-6),dim=-1)
        return {"embedding":z, "gate":w, "gate_logits":gate_logits}'''
        if old not in source:
            raise RuntimeError("Could not patch the reliability gate to expose logits")
        set_text(cell, source.replace(old, new))

    if cell["cell_type"] == "code" and "EXP={" in source:
        start = source.index("EXP={")
        end = source.index("}", start) + 1
        exp = '''EXP={"run_mode":"full", "epochs":12,"patience":3,"ssl_epochs":2,"seed":42,"batch_size":32,
     "lr_grid":[1e-4,3e-4,1e-3],"train_seeds":[17,42,73],"weight_decay":1e-3,
     "ssl_lr":3e-4,"dim":128,"retrieval_temperature":0.07,
     "lambda_consistency":0.1,"lambda_corruption":0.2,"lambda_evidence":0.1,
     "evidence_margin":0.02,"evidence_tau":0.5,"corruption_fraction":0.25,"corruption_noise":0.25,
     "domain_order":["1.0","2.0"],"text_model":"sentence-transformers/all-MiniLM-L6-v2",
     "bendr_repo":"braindecode/braindecode-bendr"}'''
        source = source[:start] + exp + source[end:]
        source = source.replace('exploratory_full_v1', 'exploratory_full_v2')
        set_text(cell, source)

    if cell["cell_type"] == "code" and "Configuration loaded. No training/evaluation cells exist." in source:
        set_text(cell, source.replace(
            "Configuration loaded. No training/evaluation cells exist.",
            "Configuration loaded. Full training, validation search and evaluation follow below."))

notebook["cells"][0]["source"] = [line + "\n" for line in '''# ZuCo sentence retrieval: exploratory v2 training run

This notebook trains and evaluates ZuCo 1.0 SR and ZuCo 2.0 NR as separate domains. The proposed v2 candidate augments the existing reliability gate with (1) synthetic-corruption supervision of patch reliability, (2) embedding consistency across clean/corrupted EEG views, and (3) a counterfactual patch-evidence margin comparing removal of a gate-selected patch with removal of a random patch. These are hypotheses to test, not guaranteed improvements or established novelty. BENDR is an approximate pretrained transfer adapter; ETER and Brain-CLIPLM are explicitly simplified proxies. No ablations are included.

The full run searches three learning rates for each of four model paths in each domain, using three training seeds and validation-only checkpoint/configuration selection (72 planned fits; early stop by validation subject-macro R@1, max 12 epochs). The test candidate pool is every distinct test sentence and is identical across methods within a domain. Only selected configurations are tested. The previous test outputs have already been inspected, so this run is still exploratory and cannot provide an independent confirmatory claim. Reserve new independent subjects/data for confirmation.

**Preflight / blockers:** Kaggle mirrors have `Unknown` license and official-source mapping is unverified. The 105-channel row order and BENDR montage/sampling projection are provisional, not validated against the original preprocessing. Internet is needed for dependencies and pretrained weights. Select a Kaggle GPU; the code uses only `cuda:0`, even when T4x2 is selected. Run All stops on unresolved data/schema/dependency guards rather than fabricating results.

Data sources and literature pointers: https://doi.org/10.1038/sdata.2018.291 ; https://osf.io/2urht/overview ; https://doi.org/10.3389/fnhum.2021.653659 ; https://arxiv.org/html/2408.04679v1 ; https://doi.org/10.3389/fnins.2026.1899770'''.splitlines()]

first_v2 = next((i for i, c in enumerate(notebook["cells"])
                 if c["cell_type"] == "markdown" and "## 6. Separate domain datasets" in text_of(c)), None)
if first_v2 is None:
    raise RuntimeError("Could not locate the old training sections to replace")
notebook["cells"] = notebook["cells"][:first_v2]

notebook["cells"].extend([
    markdown('''## 6. Domain-specific datasets, train-only quality statistics and model wrappers

All model paths use the same frozen sentence embeddings, split rows, batch size, validation metric and learning-rate search. Robust scaling and quality-feature statistics are fitted on training rows only for each domain. ZuCo 1 SR and ZuCo 2 NR are never pooled.'''),
    code('''# Dataset and shared model/training utilities
from torch.utils.data import Dataset, DataLoader

MODEL_NAMES=["proposed_v2","bendr_pretrained","eter_proxy","anchor_proxy"]

class Trials(Dataset):
    def __init__(self,frame,quality_mean,quality_sd,med,sd):
        self.rows=frame.to_dict("records")
        self.q_mean=np.asarray(quality_mean,dtype=np.float32)
        self.q_sd=np.asarray(quality_sd,dtype=np.float32)
        self.med=np.asarray(med,dtype=np.float32)
        self.sd=np.asarray(sd,dtype=np.float32)
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        row=self.rows[i]
        x,q=load_model_input(row,self.med,self.sd,CFG["patches"],patch_n)
        q=(q-torch.from_numpy(self.q_mean))/torch.from_numpy(self.q_sd)
        return x,q,text_vectors[row["text"]],row["stimulus"],row["subject"],row["text"]

def quality_statistics(frame,med,sd):
    qs=[]
    for row in frame.to_dict("records"):
        _,q=load_model_input(row,med,sd,CFG["patches"],patch_n)
        qs.append(q.numpy())
    a=np.concatenate(qs,axis=0)
    return a.mean(0).astype(np.float32),np.maximum(a.std(0),1e-5).astype(np.float32)

def domain_data(version):
    data=prepared_df[prepared_df.version==version]
    parts={s:data[data.split==s].copy() for s in ["train","val","test"]}
    if min(len(f) for f in parts.values())<1: raise ValueError(f"Missing split in {version}")
    for key in ["stimulus","subject"]:
        groups=[set(f[key]) for f in parts.values()]
        if any(groups[i]&groups[j] for i in range(3) for j in range(i+1,3)):
            raise ValueError(f"{key} disjointness failure in {version}")
    train=np.concatenate([np.load(p,allow_pickle=False)[:,::2] for p in parts["train"].signal_path],axis=1)
    med=np.median(train,axis=1).astype(np.float32)
    sd=np.maximum(1.4826*np.median(np.abs(train-med[:,None]),axis=1),1e-6).astype(np.float32)
    domain_dir=run_dir/version
    domain_dir.mkdir(parents=True,exist_ok=True)
    np.savez(domain_dir/"domain_scaler.npz",median=med,scale=sd)
    q_mean,q_sd=quality_statistics(parts["train"],med,sd)
    datasets={s:Trials(f,q_mean,q_sd,med,sd) for s,f in parts.items()}
    return parts,datasets,(q_mean,q_sd,med,sd)

def collate(samples):
    x,q,t,stim,subj,text=zip(*samples)
    return torch.stack(x),torch.stack(q),torch.stack(t),list(stim),list(subj),list(text)

class TextProjection(nn.Module):
    def __init__(self,base,out_dim):
        super().__init__();self.base=base;self.head=nn.Linear(EXP["dim"],out_dim)
    def forward(self,x,q=None):
        if isinstance(self.base,ReliabilityEvidenceEncoder):
            details=self.base(x,q)
            return F.normalize(self.head(details["embedding"]),dim=-1)
        z=self.base(x)
        if isinstance(z,dict):z=z["embedding"]
        return F.normalize(self.head(z),dim=-1)

def make_model(name):
    if name=="proposed_v2": return TextProjection(ReliabilityEvidenceEncoder(CHANNELS),TEXT_DIM).to(DEVICE)
    if name=="eter_proxy": return TextProjection(ETERStyleConformerProxy(CHANNELS),TEXT_DIM).to(DEVICE)
    if name=="anchor_proxy": return TextProjection(BrainCLIPLMStyleAnchorProxy(CHANNELS),TEXT_DIM).to(DEVICE)
    if name=="bendr_pretrained": return BENDRTransfer(TEXT_DIM).to(DEVICE)
    raise KeyError(name)

def encode_model(model,x,q):
    return F.normalize(model(x,q) if isinstance(model,(TextProjection,BENDRTransfer)) else model(x),dim=-1)

def multi_positive_loss(z,t,stim):
    logits=(z@F.normalize(t,dim=-1).T)/EXP["retrieval_temperature"]
    pos=torch.tensor([[a==b for b in stim] for a in stim],device=logits.device)
    logpos=torch.logsumexp(logits.masked_fill(~pos,-1e4),dim=1)
    return (torch.logsumexp(logits,dim=1)-logpos).mean()

def quality_from_tensor(x,stats):
    q_mean,q_sd,med,sd=stats
    med_t=torch.as_tensor(med,device=x.device,dtype=x.dtype)[None,None,:,None]
    sd_t=torch.as_tensor(sd,device=x.device,dtype=x.dtype)[None,None,:,None]
    raw=x*sd_t+med_t
    flat=raw.abs().flatten(2)
    diff=raw.diff(dim=-1).abs()
    raw_q=torch.stack([flat.median(-1).values,flat.amax(-1),
                       (diff<1e-8).float().mean((2,3)),diff.mean((2,3))],dim=-1)
    qm=torch.as_tensor(q_mean,device=x.device,dtype=x.dtype)
    qs=torch.as_tensor(q_sd,device=x.device,dtype=x.dtype)
    return (raw_q-qm)/qs

def corrupt_patches(x):
    b,p,c,t=x.shape
    k=max(1,round(p*EXP["corruption_fraction"]))
    idx=torch.rand((b,p),device=x.device).topk(k,dim=1).indices
    mask=torch.zeros((b,p),device=x.device,dtype=torch.bool).scatter_(1,idx,True)
    noisy=x+EXP["corruption_noise"]*torch.randn_like(x)
    drop=(torch.rand((b,p),device=x.device)<0.5)&mask
    augmented=torch.where(mask[:,:,None,None],noisy,x)
    augmented=torch.where(drop[:,:,None,None],torch.zeros_like(augmented),augmented)
    return augmented,mask

def ssl_warmup(model,train_ds,folder):
    base=model.base
    decoder=nn.Linear(EXP["dim"],CHANNELS).to(DEVICE)
    optimizer=torch.optim.AdamW(base.parameters(),lr=EXP["ssl_lr"],weight_decay=EXP["weight_decay"])
    loader=DataLoader(train_ds,batch_size=EXP["batch_size"],shuffle=True,collate_fn=collate,num_workers=0)
    for epoch in range(EXP["ssl_epochs"]):
        base.train();decoder.train();losses=[]
        for x,q,_,_,_,_ in loader:
            x=x.to(DEVICE);q=q.to(DEVICE)
            mask=torch.rand((x.shape[0],x.shape[1]),device=DEVICE)<0.25
            mask[:,0]=True
            h=base.context(base.stem(x.masked_fill(mask[:,:,None,None],0)))
            loss=F.smooth_l1_loss(decoder(h)[mask],x.mean(-1)[mask])
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(base.parameters(),1.0);optimizer.step()
            losses.append(float(loss.detach().cpu()))
        print(folder.name,"ssl_epoch",epoch+1,"loss",float(np.mean(losses)),flush=True)
    del decoder,optimizer

def encode_split(model,ds):
    loader=DataLoader(ds,batch_size=EXP["batch_size"],shuffle=False,collate_fn=collate,num_workers=0)
    zs=[];texts=[];subjects=[];stimuli=[]
    model.eval()
    with torch.no_grad():
        for x,q,_,ids,people,sentences in loader:
            zs.append(encode_model(model,x.to(DEVICE),q.to(DEVICE)).cpu())
            texts+=sentences;subjects+=people;stimuli+=ids
    return torch.cat(zs),texts,subjects,stimuli

def retrieval_metrics(z,texts,subjects):
    candidates=sorted(set(texts))
    if len(candidates)<2: raise ValueError("Need at least two unique candidate sentences")
    targets=torch.stack([text_vectors[s] for s in candidates])
    scores=z@targets.T
    lookup={s:i for i,s in enumerate(candidates)}
    rows=[]
    for i,text in enumerate(texts):
        order=torch.argsort(scores[i],descending=True,stable=True).tolist()
        rank=order.index(lookup[text])+1
        rows.append({"subject":subjects[i],"rank":rank})
    frame=pd.DataFrame(rows)
    frame["r1"]=(frame["rank"]==1).astype(float)
    frame["r5"]=(frame["rank"]<=5).astype(float)
    frame["mrr"]=1/frame["rank"]
    subject=frame.groupby("subject",sort=True)[["r1","r5","mrr"]].mean()
    return {"r1":float(frame.r1.mean()),"r5":float(frame.r5.mean()),
            "mrr":float(frame.mrr.mean()),"subject_macro_r1":float(subject.r1.mean()),
            "subject_macro_r5":float(subject.r5.mean()),"subject_macro_mrr":float(subject.mrr.mean()),
            "n_candidates":len(candidates),"n_subjects":int(frame.subject.nunique()),"n_trials":len(frame)}

def validation_metrics(model,ds):
    z,texts,subjects,_=encode_split(model,ds)
    return retrieval_metrics(z,texts,subjects)

# Reproducible masked-patch reconstruction warm-up is used only for the proposed model.
def fit_one(version,name,ds,stats,lr,seed):
    folder=run_dir/version/name/f"lr-{lr:g}"/f"seed-{seed}"
    folder.mkdir(parents=True,exist_ok=True)
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    model=make_model(name)
    if name=="proposed_v2":ssl_warmup(model,ds["train"],folder)
    loader=DataLoader(ds["train"],batch_size=EXP["batch_size"],shuffle=True,collate_fn=collate,num_workers=0)
    optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=lr,
                                weight_decay=EXP["weight_decay"])
    best_r1=-1.0;best_mrr=-1.0;best_epoch=0;stale=0;history=[]
    for epoch in range(1,EXP["epochs"]+1):
        model.train();epoch_losses=[]
        for x,q,t,ids,_,_ in loader:
            x=x.to(DEVICE);q=q.to(DEVICE);t=t.to(DEVICE)
            if name!="proposed_v2":
                z=encode_model(model,x,q)
                loss=multi_positive_loss(z,t,ids)
            else:
                original=model.base(x,q)
                z=F.normalize(model.head(original["embedding"]),dim=-1)
                x_aug,corrupt=corrupt_patches(x)
                q_aug=quality_from_tensor(x_aug,stats)
                augmented=model.base(x_aug,q_aug)
                z_aug=F.normalize(model.head(augmented["embedding"]),dim=-1)
                loss_retrieval=multi_positive_loss(torch.cat([z,z_aug]),torch.cat([t,t]),ids+ids)
                loss_consistency=(1-F.cosine_similarity(z,z_aug,dim=-1)).mean()
                gate_target=torch.where(corrupt,torch.full_like(augmented["gate_logits"],0.1),
                                        torch.full_like(augmented["gate_logits"],0.9))
                loss_corruption=F.binary_cross_entropy_with_logits(augmented["gate_logits"],gate_target)
                selected=F.gumbel_softmax(original["gate_logits"],tau=EXP["evidence_tau"],hard=True,dim=1)
                x_selected=x*(1-selected[:,:,None,None])
                q_selected=quality_from_tensor(x_selected,stats)
                z_selected=encode_model(model,x_selected,q_selected)
                random_scores=torch.rand_like(original["gate_logits"]).masked_fill(selected.detach()>0.5,-1.0)
                random_index=random_scores.argmax(dim=1)
                control=F.one_hot(random_index,num_classes=x.shape[1]).to(x.dtype)
                x_control=x*(1-control[:,:,None,None])
                q_control=quality_from_tensor(x_control,stats)
                z_control=encode_model(model,x_control,q_control)
                score=(z*t).sum(-1)
                drop_selected=score-(z_selected*t).sum(-1)
                drop_control=score-(z_control*t).sum(-1)
                loss_evidence=F.relu(EXP["evidence_margin"]-(drop_selected-drop_control)).mean()
                loss=loss_retrieval+EXP["lambda_consistency"]*loss_consistency+\
                     EXP["lambda_corruption"]*loss_corruption+EXP["lambda_evidence"]*loss_evidence
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step()
            epoch_losses.append(float(loss.detach().cpu()))
        val=validation_metrics(model,ds["val"])
        record={"epoch":epoch,"train_loss":float(np.mean(epoch_losses)),**val}
        history.append(record)
        (folder/"progress.json").write_text(json.dumps(history,indent=2))
        print(version,name,"lr",lr,"seed",seed,record,flush=True)
        improved=(val["subject_macro_r1"]>best_r1+1e-12 or
                  (abs(val["subject_macro_r1"]-best_r1)<=1e-12 and val["subject_macro_mrr"]>best_mrr))
        if improved:
            best_r1=val["subject_macro_r1"];best_mrr=val["subject_macro_mrr"];best_epoch=epoch;stale=0
            torch.save({"model":model.state_dict(),"epoch":epoch,"lr":lr,"seed":seed,
                        "validation":val},folder/"best.pt")
        else:
            stale+=1
            if stale>=EXP["patience"]:break
    best=torch.load(folder/"best.pt",map_location="cpu",weights_only=True)
    return {"version":version,"model":name,"lr":lr,"seed":seed,
            "best_epoch":int(best["epoch"]),"best_validation_subject_macro_r1":best_r1,
            "best_validation_subject_macro_mrr":best_mrr,"checkpoint":str(folder/"best.pt"),
            "history":str(folder/"progress.json")}
'''),
    markdown('''## 7. Validation-only configuration selection and full-candidate test evaluation

Each model/domain receives the same three learning rates and three seeds. The learning rate is selected by mean validation subject-macro R@1 across seeds (tie-break: validation subject-macro MRR, then smaller LR); early stopping is also validation-only. The selected configuration alone is evaluated on test. Validation/test retrieval both rank against every unique sentence in that split, not a sampled 20-way pool. Metrics include pooled trial results and macro averages across held-out subjects; seed variability is model-training variability, not a population-level confidence interval. The proposed model additionally reports a test-time diagnostic: the correct-text score drop after removing its highest-gated patch versus an equally sized random different patch. This intervention is selected from EEG only, but the random control is not quality-matched and cannot establish causality. Gaussian-noise R@1 is another diagnostic, not proof of semantic grounding.'''''),
    code('''# Test on the complete, domain-specific candidate pool and write per-seed records

def counterfactual_support_diagnostic(model,ds,stats):
    if not (isinstance(model,TextProjection) and isinstance(model.base,ReliabilityEvidenceEncoder)):
        return {"counterfactual_selected_drop":None,"counterfactual_control_drop":None,
                "counterfactual_gap":None,"counterfactual_subject_macro_gap":None}
    loader=DataLoader(ds["test"],batch_size=EXP["batch_size"],shuffle=False,collate_fn=collate,num_workers=0)
    generator=torch.Generator(device="cpu").manual_seed(991)
    rows=[];model.eval()
    with torch.no_grad():
        for x,q,t,_,people,_ in loader:
            x=x.to(DEVICE);q=q.to(DEVICE);t=t.to(DEVICE)
            details=model.base(x,q)
            z=F.normalize(model.head(details["embedding"]),dim=-1)
            chosen=details["gate_logits"].argmax(dim=1)
            chosen_mask=F.one_hot(chosen,num_classes=x.shape[1]).to(x.dtype)
            random_scores=torch.rand(details["gate_logits"].shape,generator=generator).to(DEVICE)
            random_scores.scatter_(1,chosen[:,None],-1.0)
            random_index=random_scores.argmax(dim=1)
            control_mask=F.one_hot(random_index,num_classes=x.shape[1]).to(x.dtype)
            z_selected=encode_model(model,x*(1-chosen_mask[:,:,None,None]),
                                    quality_from_tensor(x*(1-chosen_mask[:,:,None,None]),stats))
            z_control=encode_model(model,x*(1-control_mask[:,:,None,None]),
                                   quality_from_tensor(x*(1-control_mask[:,:,None,None]),stats))
            score=(z*t).sum(-1)
            selected_drop=score-(z_selected*t).sum(-1)
            control_drop=score-(z_control*t).sum(-1)
            for i,person in enumerate(people):
                rows.append({"subject":person,"selected_drop":float(selected_drop[i].cpu()),
                             "control_drop":float(control_drop[i].cpu())})
    frame=pd.DataFrame(rows)
    frame["gap"]=frame.selected_drop-frame.control_drop
    subject=frame.groupby("subject",sort=True).gap.mean()
    return {"counterfactual_selected_drop":float(frame.selected_drop.mean()),
            "counterfactual_control_drop":float(frame.control_drop.mean()),
            "counterfactual_gap":float(frame.gap.mean()),
            "counterfactual_subject_macro_gap":float(subject.mean())}

def test_one(model,ds,version,name,seed,lr,meta,stats):
    subset=ds["test"]
    z,texts,subjects,stimuli=encode_split(model,subset)
    candidates=sorted(set(texts))
    targets=torch.stack([text_vectors[s] for s in candidates])
    lookup={s:i for i,s in enumerate(candidates)}
    loader=DataLoader(subset,batch_size=EXP["batch_size"],shuffle=False,collate_fn=collate,num_workers=0)
    generator=torch.Generator(device="cpu").manual_seed(199)
    noise_z=[]
    model.eval()
    with torch.no_grad():
        for x,q,_,_,_,_ in loader:
            surrogate=torch.randn(x.shape,generator=generator,dtype=x.dtype).to(DEVICE)
            q_noise=quality_from_tensor(surrogate,stats)
            noise_z.append(encode_model(model,surrogate,q_noise).cpu())
    noise_z=torch.cat(noise_z)
    rows=[]
    for i,true_text in enumerate(texts):
        order=torch.argsort(z[i]@targets.T,descending=True,stable=True).tolist()
        noise_order=torch.argsort(noise_z[i]@targets.T,descending=True,stable=True).tolist()
        rank=order.index(lookup[true_text])+1
        noise_rank=noise_order.index(lookup[true_text])+1
        rows.append({"version":version,"model":name,"seed":seed,"lr":lr,
                     "subject":subjects[i],"stimulus":stimuli[i],"true_text":true_text,
                     "predicted_text":candidates[order[0]],"rank":rank,"noise_rank":noise_rank,
                     "candidate_count":len(candidates)})
    frame=pd.DataFrame(rows)
    frame["r1"]=(frame["rank"]==1).astype(float)
    frame["r5"]=(frame["rank"]<=5).astype(float)
    frame["mrr"]=1/frame["rank"]
    frame["noise_r1"]=(frame["noise_rank"]==1).astype(float)
    frame["noise_r5"]=(frame["noise_rank"]<=5).astype(float)
    subject=frame.groupby("subject",sort=True)[["r1","r5","mrr","noise_r1","noise_r5"]].mean()
    result={"version":version,"model":name,"seed":seed,"selected_lr":lr,
            "pooled_r1":float(frame.r1.mean()),"pooled_r5":float(frame.r5.mean()),
            "pooled_mrr":float(frame.mrr.mean()),"subject_macro_r1":float(subject.r1.mean()),
            "subject_macro_r5":float(subject.r5.mean()),"subject_macro_mrr":float(subject.mrr.mean()),
            "noise_r1":float(frame.noise_r1.mean()),"noise_subject_macro_r1":float(subject.noise_r1.mean()),
            "n_trials":len(frame),"n_subjects":int(frame.subject.nunique()),"n_candidates":len(candidates),
            "chance_r1":1/len(candidates),"chance_r5":min(5,len(candidates))/len(candidates),
            **counterfactual_support_diagnostic(model,ds,stats),**meta}
    folder=Path(meta["checkpoint"]).parent
    frame.to_csv(folder/"test_predictions.csv",index=False)
    (folder/"test_metrics.json").write_text(json.dumps(result,indent=2))
    return result

if EXP["run_mode"]=="preflight":
    print("PREFLIGHT ONLY: data/model checks complete; no fit was run")
else:
    expected_fits=len(EXP["domain_order"])*len(MODEL_NAMES)*len(EXP["lr_grid"])*len(EXP["train_seeds"])
    print("Planned supervised fits:",expected_fits,"(plus proposed-model SSL warm-ups)",flush=True)
    search_rows=[];selected_rows=[];test_rows=[]
    for version in EXP["domain_order"]:
        parts,ds,stats=domain_data(version)
        print("DOMAIN",version,"split rows",{s:len(f) for s,f in parts.items()},
              "full candidate counts",{s:int(f.text.nunique()) for s,f in parts.items()},flush=True)
        method_runs={}
        for name in MODEL_NAMES:
            config_runs=[]
            for lr in EXP["lr_grid"]:
                seed_runs=[]
                for seed in EXP["train_seeds"]:
                    meta=fit_one(version,name,ds,stats,lr,seed)
                    validation=json.loads(Path(meta["history"]).read_text())
                    best_epoch_record=max(validation,key=lambda r:(r["subject_macro_r1"],r["subject_macro_mrr"]))
                    row={k:v for k,v in meta.items() if k not in {"history"}}
                    row.update({"validation_subject_macro_r1":best_epoch_record["subject_macro_r1"],
                                "validation_subject_macro_mrr":best_epoch_record["subject_macro_mrr"],
                                "validation_r1":best_epoch_record["r1"],"validation_mrr":best_epoch_record["mrr"]})
                    search_rows.append(row);seed_runs.append(row)
                    pd.DataFrame(search_rows).to_csv(run_dir/"validation_search_partial.csv",index=False)
                    if torch.cuda.is_available():torch.cuda.empty_cache()
                config_runs.append({"lr":lr,"seed_runs":seed_runs,
                    "mean_validation_subject_macro_r1":float(np.mean([r["validation_subject_macro_r1"] for r in seed_runs])),
                    "mean_validation_subject_macro_mrr":float(np.mean([r["validation_subject_macro_mrr"] for r in seed_runs]))})
            chosen=max(config_runs,key=lambda r:(r["mean_validation_subject_macro_r1"],
                                                  r["mean_validation_subject_macro_mrr"],-r["lr"]))
            method_runs[name]=chosen
            selected={"version":version,"model":name,"selected_lr":chosen["lr"],
                      "selection_metric":"mean validation subject-macro R@1 across 3 seeds",
                      "validation_subject_macro_r1":chosen["mean_validation_subject_macro_r1"],
                      "validation_subject_macro_mrr":chosen["mean_validation_subject_macro_mrr"]}
            selected_rows.append(selected)
            pd.DataFrame(selected_rows).to_csv(run_dir/"selected_configs_partial.csv",index=False)
        for name,chosen in method_runs.items():
            for meta in chosen["seed_runs"]:
                model=make_model(name)
                checkpoint=torch.load(meta["checkpoint"],map_location="cpu",weights_only=True)
                model.load_state_dict(checkpoint["model"])
                result=test_one(model,ds,version,name,meta["seed"],chosen["lr"],meta,stats)
                test_rows.append(result)
                pd.DataFrame(test_rows).to_csv(run_dir/"results_by_seed_partial.csv",index=False)
                print("TEST_SELECTED",result,flush=True)
                del model
                if torch.cuda.is_available():torch.cuda.empty_cache()
    assert len(search_rows)==expected_fits
    assert len(selected_rows)==len(EXP["domain_order"])*len(MODEL_NAMES)
    assert len(test_rows)==len(EXP["domain_order"])*len(MODEL_NAMES)*len(EXP["train_seeds"])
    tests=pd.DataFrame(test_rows)
    tests.to_csv(run_dir/"results_by_seed.csv",index=False)
    summary=tests.groupby(["version","model"],as_index=False).agg(
        selected_lr=("selected_lr","first"),pooled_r1_mean=("pooled_r1","mean"),pooled_r1_sd=("pooled_r1","std"),
        pooled_r5_mean=("pooled_r5","mean"),pooled_r5_sd=("pooled_r5","std"),
        pooled_mrr_mean=("pooled_mrr","mean"),pooled_mrr_sd=("pooled_mrr","std"),
        subject_macro_r1_mean=("subject_macro_r1","mean"),subject_macro_r1_sd=("subject_macro_r1","std"),
        subject_macro_r5_mean=("subject_macro_r5","mean"),subject_macro_mrr_mean=("subject_macro_mrr","mean"),
        noise_r1_mean=("noise_r1","mean"),noise_subject_macro_r1_mean=("noise_subject_macro_r1","mean"),
        counterfactual_gap_mean=("counterfactual_gap","mean"),
        counterfactual_subject_macro_gap_mean=("counterfactual_subject_macro_gap","mean"),
        n_candidates=("n_candidates","first"),n_subjects=("n_subjects","first"))
    summary.to_csv(run_dir/"results_summary.csv",index=False)
    pd.DataFrame(search_rows).to_csv(run_dir/"validation_search.csv",index=False)
    pd.DataFrame(selected_rows).to_csv(run_dir/"selected_configs.csv",index=False)
    run_config={"experiment":EXP,"planned_fits":expected_fits,"actual_fits":len(search_rows),
                "data_provenance":str(out/"provenance.json"),"status":"exploratory complete",
                "previous_test_results_reviewed":True,
                "protocol":"Separate SR and NR domains; validation-only selection; full split candidate pools; no cross-task transfer or ablations",
                "confirmatory_claim_supported":False}
    (run_dir/"run_config.json").write_text(json.dumps(run_config,indent=2))
    print("Completed fit count:",len(search_rows),"/",expected_fits)
    print("Per-seed test rows:",len(test_rows),"Summary rows:",len(summary))
    print(summary.to_string(index=False),flush=True)
'''),
    markdown('''### Output and interpretation

`validation_search.csv` records every method/domain/learning-rate/seed validation run; `selected_configs.csv` records the validation-selected settings; `results_by_seed.csv` and `results_summary.csv` contain test results only for those selected settings. `test_predictions.csv` preserves trial-level ranks. The v2 objectives and loss weights are provisional fixed choices; the LR search does not establish them as globally optimal. The previous split's test outputs were already inspected, so any measured difference is exploratory. Do not claim the proposed method is superior unless its controlled results support that claim and an independent confirmatory evaluation is completed.''')
])

notebook["metadata"]["kaggle"] = {
    "dataSources": [
        {"sourceType": "datasetVersion", "sourceId": 14722239},
        {"sourceType": "datasetVersion", "sourceId": 14718754},
    ],
    "isInternetEnabled": True,
    "language": "python",
    "sourceType": "notebook",
}
TARGET.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(TARGET, "cells", len(notebook["cells"]))
