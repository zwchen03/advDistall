# CustoDistillPath

This repository contains the official implementation for the MICCAI 2026 paper: 
**"Harnessing Adversarial Distillation to Customise Debiased, Disease-Specific Pathology Foundation Models for Breast Cancer"**.

## Repository Structure

The project is mainly divided into two key components:

1. **`CustoDistillPath/`**: Contains the core implementation of the Adversarial Distillation framework.
   - **Phase 1**: Pre-training the Adversarial Model using Supervised Contrastive Learning (SupCon) and cross-entropy loss.
   - **Phase 2**: Training the disease-specific Student Model via multi-objective distillation (Distillation Loss + Adversarial Loss + SSL/Dino Loss).
   - **`save_coords_images/`**: Scripts for extracting features using your tailored foundation models.
2. **`evaluate_n_runs_bracs/`**: Contains the evaluation pipeline for downstream tasks (e.g., BRACS breast cancer subtyping) using Multiple Instance Learning (MIL).

## Requirements

To install the required dependencies, run:

```bash
cd CustoDistillPath
pip install -r requirements.txt
```

## Usage

### 1. Adversarial Distillation (Phase 1 & Phase 2)

All training scripts and configurations for the distillation process are located under `CustoDistillPath/`.

```bash
# Example command to run the training pipeline
python train.py --config configs/your_config.yaml
```
*(Please refer to the `configs/` directory for detailed hyperparameters, phase config, and hardware configurations.)*

### 2. Feature Extraction
After training the Student Foundation Model, extract the patch-level features for your downstream dataset (e.g., BRACS). 

### 3. Downstream Evaluation (MIL)

To evaluate the tailored foundation model on the BRACS dataset using Attention-based MIL directly with the extracted features:

```bash
cd evaluate_n_runs_bracs

# Run multiple instances of MIL training and testing
python mil_train.py --config config/your_mil_config.yaml
```

This script will automatically handle imbalanced categories across features, perform `N` runs with different random seeds, and report the metrics: Balanced Accuracy (BACC), AUC, and Weighted F1.

## Citation

If you find this code or our paper useful, please consider citing our work:

```bibtex
@inproceedings{miccai2026_advdistall,
  title={Harnessing Adversarial Distillation to Customise Debiased, Disease-Specific Pathology Foundation Models for Breast Cancer},
  author={etc},
  booktitle={Medical Image Computing and Computer Assisted Intervention -- MICCAI 2026},
  year={2026}
}
```
