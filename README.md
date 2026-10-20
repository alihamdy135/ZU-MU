# ZU-MU

Research project on EEG-to-sentence retrieval using two ZuCo domains evaluated separately: ZuCo 1.0 Sentiment Reading (SR) and ZuCo 2.0 Normal Reading (NR).

## Research status

- The v2 Kaggle notebook and its generator/validator are prepared and statically checked.
- **The v2 training/evaluation has not been run on Kaggle.** No v2 performance or improvement claim is available.
- The earlier saved run is exploratory: one seed, three test participants per domain, and 20 candidates per trial. Its results and limitations are recorded in [`research/results_ledger.md`](research/results_ledger.md).
- The ETER-style and Brain-CLIPLM-style methods in that run are proxies, not faithful reproductions of the papers. See [`research/literature_matrix.md`](research/literature_matrix.md).

## Project files

- `egg-zu-v2-full-kaggle.ipynb` — current v2 training/evaluation notebook; validation-based configuration search, separate SR/NR reporting, and no ablations.
- `build_zuco_v2_kaggle.py` — generates the v2 notebook.
- `validate_zuco_v2_notebook.py` — static notebook/AST validation.
- `egg-zu-full-kaggle.ipynb` and `build_full_kaggle.py` — earlier full-training notebook and generator.
- `zuco_readiness_architecture_kaggle.ipynb` and `build_kaggle_notebook.py` — earlier architecture/readiness notebook and generator.
- `research/` — experiment plan, literature matrix, results ledger, and project status.
- `EEG project description.pdf` — original project brief.

## Running on Kaggle

1. Create a Kaggle notebook and attach the required ZuCo dataset inputs.
2. Enable Internet and a GPU in notebook settings. The notebook code uses `cuda:0`; it does not automatically distribute training across both T4 GPUs.
3. Run `egg-zu-v2-full-kaggle.ipynb`. The planned validation search covers 72 fits across two domains, four model paths, three learning rates, and three seeds; this is a planned budget, not a completed run.
4. Inspect the generated outputs under `/kaggle/working/zuco_readiness/exploratory_full_v2` and retain run/configuration artifacts before reporting results.

The notebook locates files in the dataset root and the `Zuco1/` or `Zuco2/` subdirectories. Verify that the attached files and task labels are the intended versions before training.

To regenerate and statically validate the v2 notebook locally:

```bash
python build_zuco_v2_kaggle.py
python validate_zuco_v2_notebook.py
python -m py_compile build_zuco_v2_kaggle.py validate_zuco_v2_notebook.py
```

## Data and licensing

Raw EEG files and model checkpoints are not included in this repository. The Kaggle mirrors used during development displayed an `Unknown` license, and their byte-level identity with the official source has not been verified. Check the dataset terms and source provenance before downloading, redistributing, or publishing any data. No project-level software license has been assigned; do not assume the code is licensed for reuse.

## Research documents

- [`research/README.md`](research/README.md)
- [`research/experiment_plan.md`](research/experiment_plan.md)
- [`research/literature_matrix.md`](research/literature_matrix.md)
- [`research/results_ledger.md`](research/results_ledger.md)
