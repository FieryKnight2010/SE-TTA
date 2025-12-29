# SE-TTA: Stacked Ensemble with Test-Time Augmentation for Drug-Disease Association Prediction

A novel ensemble approach combining three complementary neural network architectures with test-time augmentation for robust drug-disease association prediction.

## Results

| Dataset | AUROC | Previous SOTA |
|---------|-------|---------------|
| Fdataset | **0.951 ± 0.009** | 0.948 (CDPMF-DDA 2025) |
| Cdataset | **0.960 ± 0.008** | 0.946 (WMAGT 2024) |

## Method Overview

SE-TTA combines:
- **12 diverse models**: 4 instances each of 3 architectures (BaselineMLP, BilinearMLP, CrossAttentionMLP)
- **Test-Time Augmentation**: 5 augmented predictions per model using noise injection
- **60 total predictions** averaged for final robust prediction

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Train Ensemble Model
```bash
python src/train_ensemble.py --dataset fdataset --n_models 5 --epochs 100
```

### Run on Cdataset
```bash
python src/train_ensemble.py --dataset cdataset --n_models 5 --epochs 100
```

## Project Structure

```
SE-TTA/
├── src/
│   ├── data_loader.py      # Data loading utilities
│   ├── models.py           # Neural network architectures
│   ├── train.py            # Single model training
│   ├── train_ensemble.py   # Ensemble training (main)
│   └── ...
├── scripts/
│   └── generate_roc_*.py   # ROC curve generation
└── requirements.txt
```

## Datasets

- **Fdataset** (Gottlieb et al., 2011): 593 drugs, 312 diseases, 1,933 associations
- **Cdataset** (Luo et al., 2017): 663 drugs, 409 diseases, 2,532 associations

## Citation

If you use this code, please cite our paper:

```bibtex
@article{kondadadi2025setta,
  title={SE-TTA: A Stacked Ensemble Approach with Test-Time Augmentation for Drug-Disease Association Prediction},
  author={Kondadadi, Rishik and McCreary, Dan},
  journal={Bioinformatics},
  year={2025}
}
```

## License

MIT License
