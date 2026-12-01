# CIFAR100N
python train.py --experiment_name C100N/CE --dataset cifar-100 \
--noise_type noisy --noise_rate 0.4 --n_epoch 10 --alg dynamic_sample_selection \
--batch_size 64 --lr 5e-4 --lr_scheduler CosineAnnealingLR --arc clip --validation_split 0.0 \
--momentum 0.9 --weight_decay 5e-4 --warmup_epoch 20 --selector 'DSS'  --alpha 0.5 \
--save_dir save/vit_backbone/

python train.py --experiment_name C100N/BASE --dataset cifar-100 \
--noise_type noisy --noise_rate 0.4 --n_epoch 10 --alg dynamic_sample_selection \
--batch_size 64 --lr 5e-4 --lr_scheduler CosineAnnealingLR --arc clip --validation_split 0.0 \
--momentum 0.9 --weight_decay 5e-4 --warmup_epoch 1 --selector 'DSS'  --alpha 0.5 \
--save_dir save/vit_backbone/

python train.py --experiment_name C100N/BASE+MDA --dataset cifar-100 \
--noise_type noisy --noise_rate 0.4 --n_epoch 10 --alg dynamic_sample_selection \
--batch_size 64 --lr 5e-4 --lr_scheduler CosineAnnealingLR --arc clip --validation_split 0.0 \
--momentum 0.9 --weight_decay 5e-4 --warmup_epoch 1 --selector 'DSS'  --alpha 0.5 \
--save_dir save/clip_backbone/ --MDA

python train.py --experiment_name C100N/DSS --dataset cifar-100 \
--noise_type noisy --noise_rate 0.4 --n_epoch 10 --alg dynamic_sample_selection \
--batch_size 64 --lr 5e-4 --lr_scheduler CosineAnnealingLR --arc clip --validation_split 0.0 \
--momentum 0.9 --weight_decay 5e-4 --warmup_epoch 1 --selector 'DSS'  --alpha 0.5 \
--save_dir save/vit_backbone/ --MDA --CCS

python train_DSS_plus.py --experiment_name C100N/DSS+ --dataset cifar-100 \
--noise_type noisy --noise_rate 0.4 --n_epoch 10 --alg DSS_plus --seed 123 \
--batch_size 64 --lr 5e-4 --lr_scheduler CosineAnnealingLR --arc clip --validation_split 0.0 \
--momentum 0.9 --weight_decay 5e-4 --warmup_epoch 1  --alpha 0.5 \
--save_dir save/vit_backbone/ --MDA --CCS



# WebVision
python train.py --experiment_name Webvision/CE --dataset webvision \
--noise_type noisy --noise_rate 0.4 --n_epoch 10 --alg dynamic_sample_selection \
--batch_size 64 --lr 5e-4 --lr_scheduler CosineAnnealingLR --arc clip --validation_split 0.0 \
--momentum 0.9 --weight_decay 5e-4 --warmup_epoch 20 --selector 'DSS'  --alpha 0.5 --decay 0.99 \
--save_dir save/vit_backbone/

python train.py --experiment_name Webvision/BASE --dataset webvision \
--noise_type noisy --noise_rate 0.4 --n_epoch 10 --alg dynamic_sample_selection \
--batch_size 64 --lr 5e-4 --lr_scheduler CosineAnnealingLR --arc clip --validation_split 0.0 \
--momentum 0.9 --weight_decay 5e-4 --warmup_epoch 1 --selector 'DSS'  --alpha 0.5 --decay 0.99 \
--save_dir save/vit_backbone/

python train.py --experiment_name Webvision/BASE+MDA --dataset webvision \
--noise_type noisy --noise_rate 0.4 --n_epoch 10 --alg dynamic_sample_selection \
--batch_size 64 --lr 5e-4 --lr_scheduler CosineAnnealingLR --arc clip --validation_split 0.0 \
--momentum 0.9 --weight_decay 5e-4 --warmup_epoch 1 --selector 'DSS'  --alpha 0.5 --decay 0.99 \
--save_dir save/vit_backbone/ --MDA

python train.py --experiment_name Webvision/DSS --dataset webvision \
--noise_type noisy --noise_rate 0.4 --n_epoch 10 --alg dynamic_sample_selection \
--batch_size 64 --lr 5e-4 --lr_scheduler CosineAnnealingLR --arc clip --validation_split 0.0 \
--momentum 0.9 --weight_decay 5e-4 --warmup_epoch 1 --selector 'DSS'  --alpha 0.5 --decay 0.99 \
--save_dir save/vit_backbone/ --MDA --CCS

python train_DSS_plus.py --experiment_name Webvision/DSS+ --dataset webvision \
--noise_type noisy --noise_rate 0.4 --n_epoch 10 --alg DSS_plus \
--batch_size 64 --lr 5e-4 --lr_scheduler CosineAnnealingLR --arc clip \
--momentum 0.9 --weight_decay 5e-4 --warmup_epoch 1  --alpha 0.5 --mixup_alpha 0.5 \
--save_dir save/vit_backbone/ --MDA --CCS


# Clothing1M
python train.py --experiment_name Clothing1M/CE --dataset clothing1m \
--noise_type noisy --noise_rate 0.4 --n_epoch 10 --alg dynamic_sample_selection \
--batch_size 64 --lr 5e-4 --lr_scheduler CosineAnnealingLR --arc clip --validation_split 0.0 \
--momentum 0.9 --weight_decay 5e-4 --warmup_epoch 20 --selector 'DSS'  --alpha 0.5 \
--save_dir save/vit_backbone/

python train.py --experiment_name Clothing1M/BASE --dataset clothing1m \
--noise_type noisy --noise_rate 0.4 --n_epoch 10 --alg dynamic_sample_selection \
--batch_size 64 --lr 5e-4 --lr_scheduler CosineAnnealingLR --arc clip --validation_split 0.0 \
--momentum 0.9 --weight_decay 5e-4 --warmup_epoch 1 --selector 'DSS'  --alpha 0.5 \
--save_dir save/vit_backbone/

python train.py --experiment_name Clothing1M/BASE+MDA --dataset clothing1m \
--noise_type noisy --noise_rate 0.4 --n_epoch 10 --alg dynamic_sample_selection \
--batch_size 64 --lr 5e-4 --lr_scheduler CosineAnnealingLR --arc clip --validation_split 0.0 \
--momentum 0.9 --weight_decay 5e-4 --warmup_epoch 1 --selector 'DSS'  --alpha 0.5 \
--save_dir save/vit_backbone/ --MDA

python train.py --experiment_name Clothing1M/DSS --dataset clothing1m \
--noise_type noisy --noise_rate 0.4 --n_epoch 10 --alg dynamic_sample_selection \
--batch_size 64 --lr 5e-4 --lr_scheduler CosineAnnealingLR --arc clip --validation_split 0.0 \
--momentum 0.9 --weight_decay 5e-4 --warmup_epoch 1 --selector 'DSS'  --alpha 0.5 \
--save_dir save/vit_backbone/ --MDA --CCS

python train_DSS_plus4c1m.py --experiment_name Clothing1M/DSS+ --dataset clothing1m \
--noise_type noisy --noise_rate 0.4 --n_epoch 10 --alg DSS_plus \
--batch_size 64 --lr 5e-4 --lr_scheduler CosineAnnealingLR --arc clip \
--momentum 0.9 --weight_decay 5e-4 --warmup_epoch 1 --alpha 0.5 --mixup_alpha 0.5 \
--save_dir save/vit_backbone/ --MDA --CCS

