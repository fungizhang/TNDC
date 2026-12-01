# Debiased Sample Selection for Learning with Noisy Labels

This repository is the official implementation of: Debiased Sample Selection for Learning with Noisy Labels.

## Requirements

To install requirements:

```setup
pip install -r requirements.txt
```


## Dataset
Download datasets and modify 'path_to_data' in [./script](./script).


## Training
- Code for sample selection methods is in [train.py](./train.py) and [./algorithm](./algorithm)
- Code for DSS+ is in [train_DSS_plus.py](./train_DSS_plus.py), [train_DSS_plus4c1m.py](./train_DSS_plus4c1m.py), [train_DSS_plus_with_fc.py](./train_DSS_plus_with_fc.py)
- [./script](./script) provides scripts to reproduce our results.
