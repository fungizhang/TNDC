#!/bin/bash
python train_DSS_plus.py --dataset cifar-10 --noise_type worst --noise_rate 0.4 \
--experiment_name CIFAR10N_Worst/ --arc preact18 --seed 1 --save_dir save/DSS_plus/ --n_epoch 300 \
--batch_size 128 --lr 0.02 --lr_scheduler CosineAnnealingLR --min_lr 0.0004 --weight_decay 0.0005 \
--warmup_epoch 20 --MDA --CCS --prior_decay 0.99 --alpha 0.10 --mixup_alpha 4.0 --cr_weight 2.0


python train_DSS_plus.py --dataset cifar-100 --noise_type noisy --noise_rate 0.4 \
--experiment_name CIFAR100N_Noisy/ --arc preact18 --seed 1 --save_dir save/DSS_plus/ --n_epoch 300 \
--batch_size 128 --lr 0.02 --lr_scheduler CosineAnnealingLR --min_lr 0.0004 --weight_decay 0.0005 \
--warmup_epoch 30 --MDA --CCS --prior_decay 0.99 --alpha 0.10 --mixup_alpha 4.0
