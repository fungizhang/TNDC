#!/bin/bash
DATA_DIR='path_to_data'
bash ./script/BASE_MDA_CCS/cifar-10.sh symmetric 0.5 30 $DATA_DIR
bash ./script/BASE_MDA_CCS/cifar-10.sh asymmetric 0.4 30 $DATA_DIR
bash ./script/BASE_MDA_CCS/cifar-10.sh instance 0.5 30 $DATA_DIR
bash ./script/BASE_MDA_CCS/cifar-10.sh worst 0.4 30 $DATA_DIR

bash ./script/BASE_MDA_CCS/cifar-100.sh symmetric 0.5 30 $DATA_DIR
bash ./script/BASE_MDA_CCS/cifar-100.sh asymmetric 0.4 30 $DATA_DIR
bash ./script/BASE_MDA_CCS/cifar-100.sh instance 0.5 30 $DATA_DIR
bash ./script/BASE_MDA_CCS/cifar-100.sh noisy 0.4 30 $DATA_DIR
