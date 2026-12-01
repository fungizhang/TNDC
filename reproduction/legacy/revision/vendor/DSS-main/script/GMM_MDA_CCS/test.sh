#!/bin/bash
DATA_DIR='path_to_data'
bash ./script/GMM_MDA_CCS/cifar-10.sh worst 0.4 30 $DATA_DIR 0.5
bash ./script/GMM_MDA_CCS/cifar-100.sh noisy 0.4 30 $DATA_DIR 0.5
