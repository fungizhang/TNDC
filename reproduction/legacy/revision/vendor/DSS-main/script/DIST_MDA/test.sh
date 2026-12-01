#!/bin/bash
DATA_DIR='path_to_data'
bash ./script/DIST_MDA/cifar-10.sh worst 0.4 30 $DATA_DIR 0.95
bash ./script/DIST_MDA/cifar-100.sh clean 0.0 30 $DATA_DIR 0.99
