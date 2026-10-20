import json
from pathlib import Path

OUT = Path(__file__).with_name('zuco_readiness_architecture_kaggle.ipynb')
cells = []
def md(s):
    cells.append({'cell_type':'markdown','metadata':{},'source':s.strip().splitlines(keepends=True)})
def code(s):
    cells.append({'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':s.strip().splitlines(keepends=True)})

md('''# ZuCo 1.0 + 2.0: data gates, preprocessing, and architecture only

**Scope:** This notebook loads the *Kaggle-hosted MATLAB mirrors* specified below (ZuCo 1.0 SR and ZuCo 2.0 NR); inventories data, makes a two-axis held-out split, prepares fixed EEG patches, and defines/instantiates four architectures: the proposed gate plus three adapted baselines. **It does not train, evaluate, or run ablations.** The SR-vs-NR task mismatch means prepared data are **exploratory, not a task-matched benchmark**. Architecture construction is not proof of a baseline reproduction or performance.

Attach both datasets as Kaggle inputs; the two `CFG` paths are the user-provided mount roots, and the notebook selects only the respective `Zuco1/results*_SR.mat` and `Zuco2/results*_NR.mat`. No automatic downloads or untrusted pickle loading. These Kaggle uploads have Unknown license/no source description, so their identity, reuse terms and inner schema are unverified pending audit; the official ZuCo descriptions are https://doi.org/10.1038/sdata.2018.291 and https://osf.io/2urht/overview .

**Scientific boundary:** these are *architecture adapters for one common EEG-to-sentence retrieval endpoint*, not faithful replications of the originals. BENDR is an externally pretrained EEG encoder (https://doi.org/10.3389/fnhum.2021.653659), ETER is an older ZuCo word-retrieval method (https://arxiv.org/abs/2408.04679), and Brain-CLIPLM is a newer ZuCo semantic-anchor retrieval method (https://doi.org/10.3389/fnins.2026.1899770). The latter two architectures here are simplified compatible *proxies*, not their published training or full retrieval algorithms. The pretrained branch requires an explicitly attached, compatible, trusted encoder checkpoint; it never calls a random network “pretrained.”

Kaggle T4 × 2 selection does not automatically parallelize this notebook. CPU preprocessing and small architecture construction do not require the GPUs. No training is included.''')
code('''# Configuration: edit ONLY paths and documented gates before Run All
from pathlib import Path
CFG = {
    "zuco1_root": "/kaggle/input/datasets/maukman/zuco-1-full-matlab",
    "zuco2_root": "/kaggle/input/datasets/maukman/zuco-2-full-matlab",
    "output_root": "/kaggle/working/zuco_readiness",
    "pretrained_bendr_checkpoint": "",  # Leave empty until a verified compatible checkpoint is attached.
    "input_sfreq": 500,
    "target_sfreq": 128,
    "patches": 8,
    "patch_seconds": 0.5,
    "required_channels": None,  # Set after inspecting channel metadata; do not silently trim channels.
    "max_missing_fraction": 0.01,
    "min_trials_per_split": 1,
    "seed": 42,
    "run_extraction": True,
    "build_architectures": True,
}
print("Configuration loaded. No training/evaluation cells exist.")''')
md('''## 1. Data and readiness gates

Only the filename-verified SR and NR files from these mirrors are selected. **ZuCo 1.0 SR versus ZuCo 2.0 NR is cross-task**, so do not interpret the combined data as a normal-reading-only benchmark. The loader accepts `sentenceData.content` and `sentenceData.rawData` only. It fails closed for missing/ambiguous signals, unexpectedly oriented tensors, duplicate subject files, and inconsistent channels. Mirror provenance and licenses still require verification. No stimulus text is passed to the EEG model.''')
code('''# File inventory and provenance prerequisites
import hashlib, json, re, collections
import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.signal as sig
import h5py
import torch
from pathlib import Path

def files_at(root, inner, suffix):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Attach the dataset or correct the exact Kaggle mount path: {root}")
    candidates = [root, root / inner]
    fs = sorted({f for directory in candidates if directory.is_dir()
                 for f in directory.glob(f"results*_{suffix}.mat")})
    if not fs:
        visible = sorted(p.name for p in root.iterdir())[:30]
        raise FileNotFoundError(f"No results*_{suffix}.mat at {root} or {root/inner}. First children: {visible}")
    return fs

V1_FILES = files_at(CFG["zuco1_root"], "Zuco1", "SR")
V2_FILES = files_at(CFG["zuco2_root"], "Zuco2", "NR")
assert set(V1_FILES).isdisjoint(V2_FILES)
for version, fs, expected in [("1.0", V1_FILES, "SR"), ("2.0", V2_FILES, "NR")]:
    print(version, expected, "files:", len(fs), "first:", fs[0].name, "bytes:", fs[0].stat().st_size)
    if not all(f.name.upper().endswith(f"_{expected}.MAT") for f in fs):
        raise ValueError(f"Unexpected reading task in ZuCo {version}")''')
code('''# Inspect and decode the two official MATLAB sentenceData schemas

def text_value(x):
    if isinstance(x, bytes):
        return x.decode("utf-8", errors="replace")
    if isinstance(x, str):
        return x
    a = np.asarray(x).squeeze()
    if a.dtype.kind in "ui":
        return "".join(map(chr, a.flat))
    if a.size == 1:
        return text_value(a.item())
    if a.dtype.kind in "US":
        return "".join(map(str, a.flat))
    raise ValueError(f"Unknown MATLAB text representation: {a.shape} {a.dtype}")

def subject_from_filename(path, version):
    name = path.stem
    match = re.search(r"(?:results)?([A-Z][A-Z0-9]{2,4})_", name, re.I)
    if not match:
        raise ValueError(f"Cannot verify subject ID in {path.name}; inspect official filename")
    return f"{version}:{match.group(1).upper()}"

def normalize_text(s):
    return " ".join(s.casefold().split())

def hdf_ref(f, dataset, index):
    ref = np.asarray(dataset[index, 0] if dataset.shape[0] == dataset.size else dataset[0, index]).reshape(-1)[0]
    if not isinstance(ref, h5py.Reference) or not ref:
        raise ValueError("Expected MATLAB HDF5 object reference")
    return np.asarray(f[ref][()])

def v1_rows(path):
    try:
        data = sio.loadmat(str(path), squeeze_me=True, struct_as_record=False, variable_names=["sentenceData"])
    except NotImplementedError as e:
        raise ValueError(f"Expected ZuCo 1.0 MATLAB v7, not HDF5: {path}") from e
    if "sentenceData" not in data:
        raise ValueError(f"Missing sentenceData in {path.name}")
    sentences = np.asarray(data["sentenceData"], dtype=object).reshape(-1)
    for i, sentence in enumerate(sentences):
        if not hasattr(sentence, "content") or not hasattr(sentence, "rawData"):
            raise ValueError(f"Missing content/rawData in {path.name}, sentence {i}")
        yield i, text_value(sentence.content), np.asarray(sentence.rawData)

def v2_rows(path):
    with h5py.File(path, "r") as f:
        if "sentenceData" not in f:
            raise ValueError(f"Missing sentenceData in {path.name}")
        group = f["sentenceData"]
        if not {"content", "rawData"}.issubset(group.keys()):
            raise ValueError(f"Missing content/rawData in {path.name}")
        content, raw = group["content"], group["rawData"]
        if content.size != raw.size:
            raise ValueError("Misaligned sentenceData fields")
        for i in range(content.size):
            yield i, text_value(hdf_ref(f, content, i)), hdf_ref(f, raw, i)

def orient_eeg(x, expected=None):
    x = np.asarray(x)
    if x.ndim != 2 or not np.issubdtype(x.dtype, np.number):
        raise ValueError(f"Not a numeric 2-D EEG array: {x.shape} {x.dtype}")
    allowed = {expected} if expected is not None else {105, 128}
    candidate_axes = [axis for axis, size in enumerate(x.shape) if size in allowed]
    if len(candidate_axes) != 1:
        raise ValueError(f"Ambiguous channel axis {x.shape}; set required_channels after metadata audit")
    x = x if candidate_axes[0] == 0 else x.T
    if x.shape[1] < 32:
        raise ValueError("Sentence EEG too short for preprocessing")
    return x.astype(np.float32, copy=False)

for version, fs, reader in [("1.0", V1_FILES, v1_rows), ("2.0", V2_FILES, v2_rows)]:
    i, text, raw = next(iter(reader(fs[0])))
    print(version, "first sentence index", i, "chars", len(text), "raw shape", raw.shape, "dtype", raw.dtype)
    orient_eeg(raw, CFG["required_channels"])
    if not text.strip():
        raise ValueError(f"Empty sentence in {version} sample")''')
code('''# Full inventory: metadata plus shape/QC flags, not a train/validation/test fit
records = []
for version, fs, reader in [("1.0", V1_FILES, v1_rows), ("2.0", V2_FILES, v2_rows)]:
    seen_subjects = set()
    for path in fs:
        subject = subject_from_filename(path, version)
        if subject in seen_subjects:
            raise ValueError(f"Duplicate subject file: {subject}")
        seen_subjects.add(subject)
        for index, text, raw in reader(path):
            record = dict(version=version, subject=subject, task=("SR" if version == "1.0" else "NR"), source=str(path),
                          index=index, text=text, stimulus=normalize_text(text))
            try:
                x = orient_eeg(raw, CFG["required_channels"])
                record.update(channels=x.shape[0], samples=x.shape[1],
                              missing_fraction=float(1.0 - np.isfinite(x).mean()), status="ok")
                if not record["stimulus"]:
                    record["status"] = "empty_text"
                elif record["missing_fraction"] > CFG["max_missing_fraction"]:
                    record["status"] = "missing_signal"
            except ValueError as e:
                record.update(channels=None, samples=None, missing_fraction=None, status=str(e))
            records.append(record)
manifest = pd.DataFrame.from_records(records)
if manifest.empty or set(manifest.version) != {"1.0", "2.0"}:
    raise ValueError("Both corpora must contain sentence presentations")
print("Inventory by version/status: ", manifest.groupby(["version", "status"]).size().to_string())
print("Unique subjects:", manifest.groupby("version").subject.nunique().to_dict())
print("Unique sentences:", manifest.groupby("version").stimulus.nunique().to_dict())
print("Cross-version repeated texts:", len(set(manifest.loc[manifest.version=="1.0", "stimulus"]) &
                                             set(manifest.loc[manifest.version=="2.0", "stimulus"])))
good = manifest[manifest.status == "ok"].copy()
if good.empty or good.channels.nunique() != 1:
    raise ValueError("No valid common EEG channel count; do not silently trim or pad")
if any(good.groupby("version").size().reindex(["1.0", "2.0"], fill_value=0) == 0):
    raise ValueError("No usable sentences for one corpus")
CHANNELS = int(good.channels.iloc[0]); print("Verified common channel count:", CHANNELS)
# Verify electrode names/locations and neural-vs-EOG channel selection in the attached release before publication.
''')
code('''# Two-axis split: both person and stimulus must belong to the same partition
# No training or test performance is calculated here.
def partition(items, seed):
    ordered = sorted(items, key=lambda x: hashlib.sha256(f"{seed}|{x}".encode()).hexdigest())
    n = len(ordered)
    if n < 5:
        raise ValueError("Too few independent groups for three-way split")
    a, b = max(1, int(n*0.6)), max(2, int(n*0.8))
    return {item: ("train" if i < a else "val" if i < b else "test") for i,item in enumerate(ordered)}
subject_part = partition(good.subject.unique(), CFG["seed"])
text_part = partition(good.stimulus.unique(), CFG["seed"] + 1)
good["subject_part"] = good.subject.map(subject_part)
good["stimulus_part"] = good.stimulus.map(text_part)
good["split"] = np.where(good.subject_part == good.stimulus_part, good.subject_part, "excluded_cross_edge")
print("Joint split counts: ", good.split.value_counts().to_string())
print("Distinct subjects per split: ", good.groupby("split").subject.nunique().to_string())
print("Distinct texts per split: ", good.groupby("split").stimulus.nunique().to_string())
for label in ("train", "val", "test"):
    subset = good[good.split == label]
    if len(subset) < CFG["min_trials_per_split"] or subset.subject.nunique() == 0 or subset.stimulus.nunique() == 0:
        raise ValueError(f"Insufficient joint-support in {label}; revise scientific split, do not merge groups")
for key in ("subject", "stimulus"):
    sets = [set(good.loc[good.split == p, key]) for p in ("train", "val", "test")]
    assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
if good.loc[good.split == "test", "stimulus"].nunique() < 100:
    raise ValueError("Proposed 100-candidate retrieval protocol unsupported; revise protocol before modelling")
''')
md('''## 2. Preprocessing

The input is the mirror's sentence-level `rawData`; its cleaning state is **unverified** until its schema and origin are checked. No ICA, unknown electrode dropping, or text-derived segmentation is performed here. Resampling to 128 Hz and selecting a fixed duration are **provisional**. Every example has the same tensor shape and no padding-length mask. A deterministic starting crop avoids duration-based leakage but excludes shorter trials; the notebook reports exclusions. Robust scale is fit on the training split only. Candidate baseline checkpoints may require a separately documented 256 Hz/montage adapter; do **not** pass these 128 Hz tensors into an incompatible pretrained encoder.''')
code('''# Training-only scaling and fixed-duration EEG patch export
from scipy.signal import resample_poly
import math
out = Path(CFG["output_root"]); out.mkdir(parents=True, exist_ok=True)
patch_n = int(CFG["target_sfreq"] * CFG["patch_seconds"])
required = CFG["patches"] * patch_n
scale_samples = []
exclusions = []

def signal_for(row):
    path = Path(row.source)
    reader = v1_rows if row.version == "1.0" else v2_rows
    # Read only the requested sentence; HDF5 reader streams; v7 loadmat reads one subject file.
    for i, text, x in reader(path):
        if i == row.index:
            if normalize_text(text) != row.stimulus:
                raise ValueError("Manifest vs EEG-text alignment mismatch")
            return orient_eeg(x, CHANNELS)
    raise KeyError(f"Sentence {row.index} missing from {path}")

def clean_resample(x):
    # No imputation of missing EEG; reject non-finite regions.
    if not np.isfinite(x).all():
        raise ValueError("Non-finite samples; requires an explicit channel/sample QC policy")
    y = resample_poly(x, CFG["target_sfreq"], CFG["input_sfreq"], axis=-1)
    if y.shape[1] < required:
        raise ValueError("Too short for fixed-duration patch input")
    return y[:, :required].astype(np.float32)

if CFG["run_extraction"]:
    prepared = []
    selected = good[good.split != "excluded_cross_edge"]
    for (source, version), frame in selected.groupby(["source", "version"], sort=True):
        reader = v1_rows if version == "1.0" else v2_rows
        indexed = {int(r.index):r for r in frame.itertuples(index=False)}
        encountered = set()
        for index, text, raw in reader(Path(source)):
            if index not in indexed:
                continue
            encountered.add(index)
            row = indexed[index]
            try:
                if normalize_text(text) != row.stimulus:
                    raise ValueError("Manifest vs EEG-text alignment mismatch")
                x = clean_resample(orient_eeg(raw, CHANNELS))
                if row.split == "train":
                    scale_samples.append(x[:, ::max(1, x.shape[1]//256)])
                path = out / f"{row.version.replace('.','')}_{row.subject.split(':')[1]}_{row.index:05d}.npy"
                np.save(path, x)
                prepared.append({"version":row.version,"subject":row.subject,"task":row.task,
                                 "stimulus":row.stimulus,"text":row.text,"split":row.split,
                                 "source":row.source,"source_index":int(row.index),"signal_path":str(path)})
            except ValueError as e:
                exclusions.append({"version":row.version,"subject":row.subject,"index":int(row.index),"reason":str(e)})
        if set(indexed) != encountered:
            raise ValueError(f"Selected sentence IDs not all encountered: {source}")
    if not prepared or not scale_samples:
        raise ValueError("No valid train EEG after fixed-duration preprocessing")
    prepared_df = pd.DataFrame(prepared)
    for part in ("train", "val", "test"):
        if prepared_df[prepared_df.split == part].empty:
            raise ValueError(f"No valid {part} trials after preprocessing")
    train_values = np.concatenate(scale_samples, axis=1)
    median = np.median(train_values, axis=1).astype(np.float32)
    mad = np.median(np.abs(train_values - median[:,None]), axis=1).astype(np.float32)
    scale = np.maximum(1.4826*mad, 1e-6)
    np.savez(out / "train_scaler.npz", median=median, scale=scale)
    prepared_df.to_csv(out / "prepared_manifest.csv", index=False)
    pd.DataFrame(exclusions).to_csv(out / "exclusions.csv", index=False)
    print("Prepared counts:", prepared_df.groupby(["version","split"]).size().to_dict())
    print("Excluded after initial QC:", len(exclusions))
    print("Train-only channel scaler shape:", median.shape)
    for label in ("train", "val", "test"):
        if prepared_df.loc[prepared_df.split == label, "stimulus"].nunique() == 0:
            raise ValueError(f"No stimuli after preprocessing in {label}")
    if prepared_df.loc[prepared_df.split == "test", "stimulus"].nunique() < 100:
        raise ValueError("Fixed-window exclusions reduced test candidates below proposed 100")
''')
code('''# Read-back shape and provenance manifest (no metrics, no model inference)
if CFG["run_extraction"]:
    first = np.load(prepared_df.iloc[0].signal_path, allow_pickle=False)
    assert first.shape == (CHANNELS, required)
    assert np.isfinite((first-median[:,None])/scale[:,None]).all()
    provenance = {
        "kaggle_mirror": {"1.0": "https://www.kaggle.com/datasets/maukman/zuco-1-full-matlab", "2.0": "https://www.kaggle.com/datasets/maukman/zuco-2-full-matlab"},
        "claimed_upstream_to_verify": {"1.0": "https://osf.io/q3zws/", "2.0": "https://osf.io/2urht/"},
        "source_file_paths": {"1.0": [str(f) for f in V1_FILES], "2.0": [str(f) for f in V2_FILES]},
        "task_by_version": {"1.0":"SR", "2.0":"NR"}, "task_matched_benchmark": False,
        "kaggle_mirror_license": "Unknown; verify upstream provenance and reuse permissions", "preprocessing": "Kaggle mirror sentence rawData; resample_poly; first fixed-length crop; train-only robust scaling",
        "input_sfreq_assumed": CFG["input_sfreq"], "target_sfreq": CFG["target_sfreq"],
        "channels": CHANNELS, "patches": CFG["patches"], "samples_per_patch": patch_n,
        "counts": {str(k):int(v) for k,v in prepared_df.groupby(["version","split"]).size().items()},
        "exclusion_count": len(exclusions), "seed":CFG["seed"],
        "warning": "Input sampling frequency, channel labels, rawData cleaning and Kaggle mirror provenance must be verified from attached release metadata. No training/evaluation was run."
    }
    (out/"provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print("Artifacts:", out/"prepared_manifest.csv", out/"train_scaler.npz", out/"provenance.json")
''')
md('''## 3. Proposed architecture and three baseline *adapters*

Inputs are `[B, P, C, T]`, with the same fixed `P` and `T` for all model definitions. The proposed model uses a signal-quality vector and a learned gate over patch features. No forward passes, optimizer, loss, checkpoint fitting, retrieval ranking, or metrics are executed. `BENDR` is intentionally a **fail-closed pretrained adapter**: attaching a checkpoint alone is insufficient to load it unless the exact official architecture/input adapter is also validated. ETER- and Brain-CLIPLM-style classes below are task-matched proxy *encoders*, not exact published systems (their published keyword retrieval and LLM stages are not implemented).''')
code('''# Patch conversion and signal-only quality features, shared by proposed/adapter models
# Quality components are robust amplitude, peak amplitude, flat fraction and temporal difference magnitude.
def load_model_input(record, median, scale, patches, samples_per_patch):
    x = np.load(record["signal_path"], allow_pickle=False)
    channels, n = x.shape
    if n != patches * samples_per_patch or len(median) != channels or len(scale) != channels:
        raise ValueError("Data/scaler/model shape mismatch")
    blocks = x.reshape(channels, patches, samples_per_patch).transpose(1,0,2)
    amplitude = np.median(np.abs(blocks), axis=(1,2))
    peak = np.max(np.abs(blocks), axis=(1,2))
    flat = np.mean(np.abs(np.diff(blocks,axis=-1)) < 1e-8,axis=(1,2))
    high = np.mean(np.abs(np.diff(blocks,axis=-1)),axis=(1,2))
    raw_q = np.stack([amplitude,peak,flat,high],axis=-1).astype(np.float32)
    if not np.isfinite(raw_q).all():
        raise ValueError("Non-finite quality features")
    normalized = np.clip((blocks-median[None,:,None])/scale[None,:,None],-10,10).astype(np.float32)
    return torch.from_numpy(normalized), torch.from_numpy(raw_q)

# Train-only quality-feature normalization must be fitted and frozen before any model fitting.
# The current quality descriptors are raw, signal-derived values; the gate has not been trained.
''')
code('''# Architecture definitions; these constructors never start training
import torch.nn as nn
import torch.nn.functional as F

class TemporalStem(nn.Module):
    def __init__(self, channels, dim=128):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(channels, channels, 9, padding=4, groups=channels),
                                 nn.GELU(), nn.Conv1d(channels, dim, 1), nn.GELU(),
                                 nn.AdaptiveAvgPool1d(1))
    def forward(self, x):
        if x.ndim != 4:
            raise ValueError("Expected [batch, patches, channels, time]")
        b,p,c,t = x.shape
        return self.net(x.reshape(b*p,c,t)).squeeze(-1).reshape(b,p,-1)

class ReliabilityEvidenceEncoder(nn.Module):
    def __init__(self, channels, dim=128):
        super().__init__()
        self.stem = TemporalStem(channels, dim)
        self.context = nn.TransformerEncoder(nn.TransformerEncoderLayer(dim,4,dim*2,batch_first=True),2,
                                             enable_nested_tensor=False)
        self.gate = nn.Sequential(nn.Linear(dim+4,dim//2),nn.GELU(),nn.Linear(dim//2,1))
    def forward(self, x, quality):
        if quality.shape != (*x.shape[:2],4):
            raise ValueError("Expected signal-only quality [batch, patches, 4]")
        h = self.context(self.stem(x))
        w = self.gate(torch.cat([h,quality],dim=-1)).sigmoid()
        z = F.normalize((w*h).sum(1)/(w.sum(1)+1e-6),dim=-1)
        return {"embedding":z, "gate":w.squeeze(-1)}

class ETERStyleConformerProxy(nn.Module):
    def __init__(self, channels, dim=128):
        super().__init__()
        self.stem = TemporalStem(channels,dim)
        self.block = nn.TransformerEncoder(nn.TransformerEncoderLayer(dim,4,dim*2,batch_first=True),2,
                                           enable_nested_tensor=False)
        self.projection = nn.Linear(dim,dim)
    def forward(self,x):
        return F.normalize(self.projection(self.block(self.stem(x)).mean(1)),dim=-1)

class BrainCLIPLMStyleAnchorProxy(nn.Module):
    def __init__(self,channels,dim=128,anchors=5):
        super().__init__()
        self.stem = TemporalStem(channels,dim)
        self.anchor_queries = nn.Parameter(torch.randn(anchors,dim)*0.02)
        self.attention = nn.MultiheadAttention(dim,4,batch_first=True)
        self.projection = nn.Linear(dim,dim)
    def forward(self,x):
        h = self.stem(x)
        q = self.anchor_queries[None].expand(h.shape[0],-1,-1)
        anchors,_ = self.attention(q,h,h,need_weights=False)
        return {"embedding":F.normalize(self.projection(anchors.mean(1)),dim=-1),
                "anchor_embeddings":anchors}

class PretrainedBENDRAdapter(nn.Module):
    def __init__(self, verified_encoder, output_dim, dim=128):
        super().__init__()
        if verified_encoder is None:
            raise ValueError("Attach and validate OFFICIAL BENDR encoder/checkpoint; random BENDR is not pretrained")
        if output_dim is None:
            raise ValueError("Verify BENDR encoder output dimensions on approved input adapter first")
        self.encoder = verified_encoder
        self.projection = nn.Linear(output_dim,dim)
    def forward(self,x):
        raise NotImplementedError("Official BENDR montage/256-Hz preprocessing and encoder API must be verified first")

ARCHITECTURES = {
    "proposed_reliability_evidence": ReliabilityEvidenceEncoder,
    "pretrained_BENDR_adapter_requires_checkpoint": PretrainedBENDRAdapter,
    "older_ETER_style_proxy": ETERStyleConformerProxy,
    "newer_BrainCLIPLM_style_proxy": BrainCLIPLMStyleAnchorProxy,
}
print("Architecture definitions:", list(ARCHITECTURES))
''')
code('''# Construct only the three architecture blueprints that do not require a checkpoint
# The BENDR branch remains blocked until its trusted weights and official API are attached.
if CFG["build_architectures"]:
    proposed = ReliabilityEvidenceEncoder(CHANNELS)
    older = ETERStyleConformerProxy(CHANNELS)
    newer = BrainCLIPLMStyleAnchorProxy(CHANNELS)
    for name, model in [("proposed",proposed),("older_proxy",older),("newer_proxy",newer)]:
        print(name, "parameters", sum(p.numel() for p in model.parameters()))
    if not CFG["pretrained_bendr_checkpoint"]:
        print("BENDR BLOCKED: no verified official checkpoint path; no fake random pretrained encoder created")
    else:
        ckpt = Path(CFG["pretrained_bendr_checkpoint"])
        if not ckpt.is_file() or not str(ckpt).startswith("/kaggle/input/"):
            raise FileNotFoundError("Attach trusted BENDR checkpoint as a read-only Kaggle input")
        print("BENDR checkpoint attached but NOT loaded: verify official model code, license, montage, sampling rate and checkpoint format before implementing its adapter.")
''')
md('''## Explicit blockers and handoff

- Confirm **actual** mount paths and official archive versions. This notebook does not download multi-GB files or accept unknown pickle mirrors.
- Verify source `rawData` cleaning state, sampling rate and electrode identities. Equal channel *count* is not equal montage; model building is only architectural.
- The strict subject+stimulus split and fixed-length crop may yield too few examples; a data gate stops rather than inventing a fallback split.
- BENDR requires a compatible **verified official checkpoint and preprocessing adapter**. The old/new architecture proxies are not paper replications; matching the original papers would require their full published pipelines and different inputs/objectives. No claim of three reproduced, trained, or competitive baselines is made.
- No optimizer, loss execution, training loop, evaluation, metrics, or ablation cells are present. Run this notebook on Kaggle only after attaching authorized data; the author, not this artifact, performs execution.
''')

nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.10'}},'nbformat':4,'nbformat_minor':5}
OUT.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
print(OUT, len(cells), 'cells')
