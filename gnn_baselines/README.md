# GNN baselines and AIA

[Paper](https://arxiv.org/abs/2211.02843) · [Models](src/) · [Experiments](experiments/) · [License](LICENSE)

This directory contains training code, configurations, logs and predictions for ERM, M-Mixup, FLAG and AIA on GOODMotif and MolBBBP. The experiments cover GIN, GCN, GCNII and GAT.

Run the commands below from `gnn_baselines/` in a separate Python 3.11+ environment.

## Check saved scores

```sh
python3 -m pip install -r requirements-check.txt
python3 scripts/verify.py
```

## Train a model

This example trains GCN with ERM on the MolBBBP size split.

```sh
python3 -m pip install -r requirements.txt
python3 scripts/download_data.py --dataset molbbbp
bash experiments/molbbbp-size/gcn/erm/run.sh --action train
```

For GOODMotif, use `--dataset motif`. Training outputs go to `runs/`. To check one saved score, run the experiment's `run.sh` without arguments.
