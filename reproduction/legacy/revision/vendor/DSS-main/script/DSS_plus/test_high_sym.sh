# DSS+ on high symmetric noise
################ test DSS+ with UNICON fc ###################
# CIFAR100
# NOISE RATE 0.90
python train_DSS_plus_with_fc.py --dataset cifar-100 --noise_type symmetric2 --noise_rate 0.90 \
--experiment_name CIFAR100_high_sym/0.90/DSS+ --arc preact18fc --save_dir save/DSS_plus/ --n_epoch 300 \
--batch_size 128 --lr 0.02 --lr_scheduler CosineAnnealingLR --min_lr 0.0002 --weight_decay 0.0005 \
--warmup_epoch 30 --MDA --CCS --prior_decay 0.99 --alpha 0.10 --mixup_alpha 4.0
 
python train_DSS_plus_with_fc.py --dataset cifar-100 --noise_type symmetric2 --noise_rate 0.90 \
--experiment_name CIFAR100_high_sym/0.90/no_ccs --arc preact18fc --save_dir save/DSS_plus/ --n_epoch 300 \
--batch_size 128 --lr 0.02 --lr_scheduler CosineAnnealingLR --min_lr 0.0002 --weight_decay 0.0005 \
--warmup_epoch 30 --MDA --prior_decay 0.99 --alpha 0.10 --mixup_alpha 4.0

python train_DSS_plus_with_fc.py --dataset cifar-100 --noise_type symmetric2 --noise_rate 0.90 \
--experiment_name CIFAR100_high_sym/0.90/no_mda --arc preact18fc --save_dir save/DSS_plus/ --n_epoch 300 \
--batch_size 128 --lr 0.02 --lr_scheduler CosineAnnealingLR --min_lr 0.0002 --weight_decay 0.0005 \
--warmup_epoch 30 --CCS --prior_decay 0.99 --alpha 0.10 --mixup_alpha 4.0


# NOISE RATE 0.92
python train_DSS_plus_with_fc.py --dataset cifar-100 --noise_type symmetric2 --noise_rate 0.92 \
--experiment_name CIFAR100_high_sym/0.92/DSS+ --arc preact18fc --save_dir save/DSS_plus/ --n_epoch 300 \
--batch_size 128 --lr 0.02 --lr_scheduler CosineAnnealingLR --min_lr 0.0002 --weight_decay 0.0005 \
--warmup_epoch 30 --MDA --CCS --prior_decay 0.99 --alpha 0.10 --mixup_alpha 4.0
 
python train_DSS_plus_with_fc.py --dataset cifar-100 --noise_type symmetric2 --noise_rate 0.92 \
--experiment_name CIFAR100_high_sym/0.92/no_ccs --arc preact18fc --save_dir save/DSS_plus/ --n_epoch 300 \
--batch_size 128 --lr 0.02 --lr_scheduler CosineAnnealingLR --min_lr 0.0002 --weight_decay 0.0005 \
--warmup_epoch 30 --MDA --prior_decay 0.99 --alpha 0.10 --mixup_alpha 4.0

python train_DSS_plus_with_fc.py --dataset cifar-100 --noise_type symmetric2 --noise_rate 0.92 \
--experiment_name CIFAR100_high_sym/0.92/no_mda --arc preact18fc --save_dir save/DSS_plus/ --n_epoch 300 \
--batch_size 128 --lr 0.02 --lr_scheduler CosineAnnealingLR --min_lr 0.0002 --weight_decay 0.0005 \
--warmup_epoch 30 --CCS --prior_decay 0.99 --alpha 0.10 --mixup_alpha 4.0


# NOISE RATE 0.95
python train_DSS_plus_with_fc.py --dataset cifar-100 --noise_type symmetric2 --noise_rate 0.95 \
--experiment_name CIFAR100_high_sym/0.95/DSS+ --arc preact18fc --save_dir save/DSS_plus/ --n_epoch 300 \
--batch_size 128 --lr 0.02 --lr_scheduler CosineAnnealingLR --min_lr 0.0002 --weight_decay 0.0005 \
--warmup_epoch 30 --MDA --CCS --prior_decay 0.99 --alpha 0.10 --mixup_alpha 4.0
 
python train_DSS_plus_with_fc.py --dataset cifar-100 --noise_type symmetric2 --noise_rate 0.95 \
--experiment_name CIFAR100_high_sym/0.95/no_ccs --arc preact18fc --save_dir save/DSS_plus/ --n_epoch 300 \
--batch_size 128 --lr 0.02 --lr_scheduler CosineAnnealingLR --min_lr 0.0002 --weight_decay 0.0005 \
--warmup_epoch 30 --MDA --prior_decay 0.99 --alpha 0.10 --mixup_alpha 4.0

python train_DSS_plus_with_fc.py --dataset cifar-100 --noise_type symmetric2 --noise_rate 0.95 \
--experiment_name CIFAR100_high_sym/0.95/no_mda --arc preact18fc --save_dir save/DSS_plus/ --n_epoch 300 \
--batch_size 1228 --lr 0.02 --lr_scheduler CosineAnnealingLR --min_lr 0.0002 --weight_decay 0.0005 \
--warmup_epoch 30 --CCS --prior_decay 0.99 --alpha 0.10 --mixup_alpha 4.0
