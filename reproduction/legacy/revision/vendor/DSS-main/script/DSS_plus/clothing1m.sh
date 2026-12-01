#!/bin/bash
python train_DSS_plus4c1m.py --experiment_name C1M --save_dir ./save/DSS_plus/ --MDA --CCS --temperature 2.0 --alpha 0.5 --warmup_epoch 1 --num_batches 1000 --milestones 15 --n_epoch 50
