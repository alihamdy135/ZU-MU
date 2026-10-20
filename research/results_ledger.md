# Results ledger

Values below are copied from the saved outputs in `/home/alihamdi/.hermes/profiles/research-paper/attachments/egg-zu (1).ipynb`; they are reported execution outputs, not independently rerun in this session. Keep them exploratory and do not describe the new v2 notebook as having these results.

## Executed exploratory run: `attached-egg-zu1`

| Run field | Recorded value |
|---|---|
| Data | Kaggle dataset version IDs `14722239` and `14718754`; ZuCo 1.0 SR and ZuCo 2.0 NR reported separately. Kaggle mirror license was `Unknown`; official-source mapping and raw-file checksums are not recorded here. |
| Prepared rows | ZuCo 1.0: train 847, validation 157, test 142. ZuCo 2.0: train 1,430, validation 143, test 149. Test contained 3 subjects in each domain and 20 candidates per trial. |
| Split/evaluation | Subject and stimulus partitions were disjoint by split. Validation selected checkpoints using all distinct validation texts; test used 20-way random-foil candidate pools. The validation/test candidate difficulty therefore differed. |
| Training | One seed (`42`), learning rate `3e-4`, batch size `32`, eight supervised epochs per model/domain; proposed model had two masked-patch SSL warm-up epochs. No hyperparameter search or multi-seed uncertainty estimate. |
| Methods | Proposed reliability gate; pretrained BENDR transfer adapter with approximate montage/input conversion; ETER-style proxy; Brain-CLIPLM-style proxy. The last two are not faithful reproductions. |
| Completion | Dispatcher output: 8/8 model-domain evaluations; no error outputs in its saved output cell. CUDA stdout said `True 2`; Kaggle metadata simultaneously records `accelerator: none` and `isGpuEnabled: false`. Resolve this inconsistency before citing hardware. |
| Artifacts | Checkpoint paths and metrics were printed under `/kaggle/working/zuco_readiness/exploratory_full_v1`; those paths are not proof that checkpoints/predictions were downloaded or independently retained. No code commit, full manifest/hash, runtime, or confidence intervals were captured here. |

### Saved test metrics

| Domain | Method | R@1 | R@5 | MRR | Gaussian-noise R@1 |
|---|---|---:|---:|---:|---:|
| ZuCo 1.0 SR | Proposed | 2.1% | 22.5% | 15.8% | 7.0% |
| ZuCo 1.0 SR | Pretrained BENDR adapter | 4.9% | 23.9% | 17.4% | 6.3% |
| ZuCo 1.0 SR | ETER-style proxy | 2.8% | 23.2% | 16.2% | 2.8% |
| ZuCo 1.0 SR | Brain-CLIPLM-style proxy | 5.6% | 26.8% | 19.2% | 5.6% |
| ZuCo 2.0 NR | Proposed | 8.1% | 27.5% | 20.1% | 7.4% |
| ZuCo 2.0 NR | Pretrained BENDR adapter | 5.4% | 26.8% | 19.3% | 3.4% |
| ZuCo 2.0 NR | ETER-style proxy | 7.4% | 28.2% | 20.7% | 4.7% |
| ZuCo 2.0 NR | Brain-CLIPLM-style proxy | 8.1% | 32.2% | 22.9% | 5.4% |

### Interpretation boundary

With 20 candidates, nominal chance is R@1 = 5% and R@5 = 25%. These are pooled trial-level point estimates with only three test subjects per domain and one training seed. The proposed method is not consistently superior: on SR its R@1 is below both chance and its noise-input R@1; on NR its R@1 ties the anchor proxy while its R@5/MRR are lower, and its noise R@1 is close to the EEG R@1. These data do not establish neural semantic decoding, reliable generalization, or superiority. The noise control is diagnostic, not sufficient evidence of non-neural signal removal.

The same test outputs have been viewed and influenced the decision to develop v2. Any re-evaluation on this split is exploratory/development-only; use a genuinely fresh independent subject/test cohort for confirmatory claims.

## V2 exploratory search: `egg-zu-v2-full-kaggle.ipynb`

| Status | Planned protocol / result |
|---|---|
| Build/verification | Notebook generated; 25 cells total, 16 code cells; valid JSON, all code cells parse, and saved outputs are cleared. Builder and validator scripts are in the project root. |
| Execution | **Not run on Kaggle.** No v2 training, performance, or improvement result exists. |
| Planned budget | 4 model paths × 2 separate domains × 3 learning rates × 3 seeds = 72 supervised fits, max 12 epochs with validation early stopping; proposed SSL warm-up adds compute. One GPU (`cuda:0`) is used. |
| Selection/test | Select LR by mean validation subject-macro R@1 across seeds (subject-macro MRR tie-break); evaluate only selected configurations. Rank against all unique sentences in each split; the previous run found 65 SR and 66 NR test texts, but v2 must log the counts again. Record per-seed and summary metrics, Gaussian-noise input R@1, and—on proposed_v2 only—correct-text score drop after removing the highest-gated patch versus a random different patch (diagnostic, not causal; not quality-matched). |
| Method change | Synthetic corruption-supervised gate, clean/corrupted embedding consistency, and differentiable Gumbel-selected one-patch counterfactual margin against a random different patch. Fixed provisional loss weights; they are not part of the LR search and are not established as optimal. |
| Claim status | Exploratory only; previous test outputs were reviewed. No superiority/novelty claim is supported before actual v2 results and fresh independent confirmation. |

Published values belong in the literature matrix with their own provenance and must not be presented as project results.
