# DUGR-VQA

**Disentangled Uncertainty-Gated Reasoning with Selective Calibration for Brain Tumor MRI Question Answering**

[![Dataset](https://img.shields.io/badge/Hugging%20Face-BTUMQA--120K-yellow)](https://huggingface.co/datasets/shuvomonowar00/BTUMQA-120K)
[![Task](https://img.shields.io/badge/Task-Closed--Set%2023--Class%20VQA-blue)](#scope--guardrails)
[![Benchmark](https://img.shields.io/badge/Cohort-BraTS%202021%20(1%2C251%20Patients)-green)](https://www.kaggle.com/datasets/snish9/rsnabrats20212d)

Official experimentation notebooks and publication figures for **DUGR-VQA** (`DUGR-Net` + `Q-CUR+`), a modular reliability-focused framework for closed-set brain tumor MRI question answering on **BTUMQA-120K**.

---

## Architecture

![DUGR-VQA Architecture](new/notebooks/figures/updated/fig0_dugr_vqa_architecture.png)

$$\text{DUGR-VQA} \;=\; \underbrace{\text{DUGR-Net}}_{\text{Primary Backbone (6.66M)}} \;+\; \underbrace{\text{Q-CUR+}}_{\text{Post-Prediction Calibrator (}C=0.25\text{)}}$$

- **DUGR-Net (`6.66M`):** Encodes UGTM regional MRI tokens (`V_i`) and Fourier anatomical/uncertainty priors (`A_i`) in separate Transformer streams governed by `Gate-1`, `V-Gate`, `VisUnc-Head`, and `Gate-2` under training-only stochastic concept dropout (`SCD`, `p_drop = 0.15`).
- **DUGR-Dual (`7.70M`):** Companion spatial/outage variant adding `4x4` `BiomedCLIP` patch tokens (`S_i`) controlled by `S-Gate`.
- **Q-CUR+ (`C = 0.25`):** Strictly post-prediction `L2`-regularized logistic calibrator combining logit margins, observable query context, and internal gate telemetry—**preserving 100% of backbone argmax answers**.

---

## Key Verified Results (`BTUMQA-120K`, 4 Seeds × 18,000 Test)

| Setting / Metric | Verified Result |
| :--- | :--- |
| **DUGR-VQA (`DUGR-Net + Q-CUR+`)** | **`94.50 ± 0.23%`** Acc · `0.9295` Macro-F1 · `ECE 0.0056` · **`AURC 0.0065 ± 0.0004`** (`p < 0.001` vs. 13 calibrators) |
| **Visual Noise (`2.0σ`)** | **`93.60%`** Acc (`+13.18%` over additive `Additive-Seq` `80.42%`) |
| **Selective Triage (Ambiguity-Aware)** | **`91.84%`** auto-accepted @ **`97.10%`** selective accuracy (`51.54%` true errors caught) |
| **DUGR-Dual (Spatial / Outage Variant)** | `93.73 ± 0.46%` clean · **`+0.87%`** spatial extent · **`70.37%`** recovery @ `100%` `A_i` outage (`S-Gate → 0.992`) |
| **External MedVQA (`SLAKE` / `VQA-RAD`)** | `SLAKE`: best `AURC`/`NLL` (`0.0363`/`0.3043` on `MedVInT-TE`, `p ≤ 0.001`) · `VQA-RAD`: best `Brier`/`NLL` *(sparsity limits AURC vs. Vector Scaling)* |
| **Zero-Shot OOD (`UCSF-PDGM`, 199 Disjoint)** | `72.40%` (`DUGR-Net`) / `72.35%` (`DUGR-Dual`) · **`-35.8%` to `-37.6%` AURC** · `54.82%` compound outage recovery (`DUGR-Dual`) |

---

## Datasets & Reproducibility

- **QA Benchmark (`BTUMQA-120K`):** [huggingface.co/datasets/shuvomonowar00/BTUMQA-120K](https://huggingface.co/datasets/shuvomonowar00/BTUMQA-120K) (`120,000` patient-disjoint pairs: `84k` train / `18k` val / `18k` test; `23` classes; `12` VASARI families; `0` cross-split patient overlap)
- **Paired 2D MRI Slices (BraTS 2021 2D PNGs):** [kaggle.com/datasets/snish9/rsnabrats20212d](https://www.kaggle.com/datasets/snish9/rsnabrats20212d) (`79,864` axial `240×240` PNG slices per sequence; exact `1,251`-patient match with RSNA-ASNR-MICCAI BraTS 2021)
- **External Cohorts:** `SLAKE`, `VQA-RAD`, and `UCSF-PDGM` (`199` BraTS-2021-disjoint patients; `296` overlapping cases excluded)

---

## Repository Structure

```text
DUGR-VQA/
├── README.md
└── new/
    └── notebooks/
        ├── Phase_3A–3E_*.ipynb              # EDA, text prep, anti-shortcut audit & Prior-Only/noise stress
        ├── Phase_4A–4F*.ipynb               # Backbone lineage, ablations, DUGR-Net & DUGR-Dual (4 seeds)
        ├── Phase_5A–5F*.ipynb               # Q-CUR+, 14 calibrators, VLM/VQA baselines & 33-model synthesis
        ├── Phase_6_*.ipynb                  # Complexity, Pareto frontier & selective triage utility
        ├── Phase_7_*.ipynb                  # Release packaging, 72K discordance audit & 5 case ribbons
        ├── Phase_8A–8B_*.ipynb              # SLAKE/VQA-RAD transfer & UCSF-PDGM zero-shot OOD
        ├── completed_notebooks_from_kaggle/ # Executed Kaggle notebook mirrors
        └── figures/                         # Generated plots & updated/ publication figures (PDF/PNG)
```

---

## Scope & Guardrails

- **Closed-set classification:** All evaluations formulate reasoning as **closed-set 23-class classification** over 12 VASARI families—not open-ended generative VQA or prospective hospital clinical trials.
- **Post-prediction integrity:** `Q-CUR+` calibrates confidence and triggers referral flags without modifying any backbone argmax prediction.
- **Modality transparency:** An image-blind scalar control (`Control: Prior-Only Seq`, `V_i = 0`) achieves higher clean accuracy (`95.47%` in synthesis; `95.67%` in extended stress) without ResNet variance, but collapses to `41.93%` under `100%` `A_i` outage with zero MRI failsafe.

---

## Citation

```bibtex
@article{shuvo2026dugrvqa,
  author  = {Shuvo, Monowar Hossain and Rafat, Nabil Walid and Hasan, Tawfiqul and Hamim, Sultanul Arifeen and Mridha, M. F. and Hossen, Md. Jakir},
  title   = {DUGR-VQA: Disentangled Uncertainty-Gated Reasoning with Selective Calibration for Brain Tumor MRI Question Answering},
  year    = {2026},
  note    = {Manuscript under review}
}
```

Upstream neuroimaging data credit: **RSNA-ASNR-MICCAI BraTS 2021** (Baid et al., 2021; Menze et al., 2015; Bakas et al., 2017) and **UCSF-PDGM** (Calabrese et al., 2022).
