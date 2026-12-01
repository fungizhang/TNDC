#!/bin/bash
python train_DSS_plus.py --dataset webvision --noise_rate 0.2 --experiment_name webvision/DSS+ \
--arc InceptionResNetV2 --save_dir save/DSS_plus/ --batch_size 32 --lr 0.02 \
--lr_scheduler MultiStepLR --milestones 50 100 --weight_decay 0.0001 --n_epoch 130 \
--warmup_epoch 30 --MDA --CCS --prior_decay 0.99 --alpha 0.10 --mixup_alpha 0.5 --hybrid_pseudo_label

