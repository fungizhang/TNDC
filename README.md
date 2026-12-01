<img width="3783" height="899" alt="algorithm" src="https://github.com/user-attachments/assets/40e47ce1-4e66-4b14-b12a-cf9d3fff1285" />




<h1 align="center">TNDC: Towards Reliable Label Pre-Correction via MLLM-Assisted Semantic Prototype Construction</h1>


**Abstract**: Label pre-correction is vital for noisy label learning as it mitigates the negative impact of noise during model warm-up. However, existing pre-correction methods often overlook intra-class noise distributions, leading to biased semantic prototypes and suboptimal performance. To address this, we propose TNDC, a novel pre-correction framework that leverages Multimodal Large Language Models (MLLMs) for robust semantic prototype construction. Unlike prior arts, TNDC introduces an intra-class denoising step: samples are first clustered within each class using unsupervised features to decouple noise, after which an MLLM identifies credible subclusters to form highly reliable prototypes. Furthermore, we introduce confidence-aware label correction to avoid erroneous modification of hard noise labels, along with a minimum distance threshold to filter out open-set noise, excluding irrelevant features from training. Extensive experiments on CIFAR, WebVision, and Clothing1M demonstrate that TNDC achieves state-of-the-art pre-correction accuracy and significantly boosts downstream noise-robust learning. Remarkably, under the extreme setting of 80\% instance-dependent noise, TNDC boosts the accuracy of DLD by 91.70\% on CIFAR-10 and 76.81\% on CIFAR-100. Code is available at https://github.com/fungizhang/TNDC.

## The Table of Contents


:wink: If TNDC is helpful to you, please star this repo. Thanks! :hugs: 
- [:grimacing: Dependencies and installation](#grimacing-dependencies-and-installation)
- [:partying\_face: How to run](#partying_face-how-to-run)
- [:evergreen\_tree: Detail of our method](#-detail-of-our-method)
- [:smiley: Citation](#smiley-citation)
- [:phone: Contact](#phone-contact)

##  :grimacing: Dependencies and installation
Before running or modifying the code, you need to:
- Make sure Anaconda or Miniconda is installed.
- Clone this repo to your machine.
  
  ```
  # git clone this repository
  git clone https://github.com/fungizhang/TNDC.git
  cd TNDC

  # create new anaconda env 
  conda create -n TNDC python=3.10 -y
  conda activate TNDC
  ```

- Core packages are listed in `requirements.txt`. `requirements-observed.txt` records the inspected server environment; it is not a lockfile for every historical experiment.
  ```
  # install python dependencies
  pip install -r requirements.txt
  ```


## 🥳 How to Run:

The steps below introduce **TNDC (Label Pre-correction)**. Start with the
[data and model download guide](docs/DOWNLOADS.md), which specifies filenames and
directory layouts. The parameterized paper implementation is
`TNDC_mod_labels_mllm_r3.py`; the main entry point delegates to it.
Use `python TNDC_mod_labels_mllm.py --help` for paths and ablation options.

Paper experiment sources and their artifact manifest are collected under
`reproduction/`. Generated features and arbitration caches are kept outside Git;
the manifest records the source of each artifact. Repository checks do not
constitute a new training run. Downstream implementations retain their own dependencies.

The loss-analysis steps below are diagnostic experiments; they are not prerequisites
for label pre-correction.

### 1. Train and Save Loss Data

Train the initial model to collect loss statistics for noise identification.

```bash
python train_and_save_losses.py --output_dir ./exp_results/loss_analysis1

```

### 2. Plot Loss Distribution

Visualize the loss distribution to analyze clean vs. noisy data.

```bash
python plot_loss_distribution.py --data_path ./exp_results/loss_analysis1/losses_data.npz --output_dir ./exp_results/loss_analysis1/plots

```

### 3. Label Pre-correction

Prepare CIFAR images and DINOv2 features (skip feature extraction when restoring the matching archived cache):

```bash
python extract_cifar_images.py --dataset_name cifar10 --root_dir ./datasets/cifar-10-batches-py --output_dir ./datasets/cifar10_images/train
python extract_features.py --dataset_name cifar10 --root ./datasets/cifar-10-batches-py --split train --device cuda:0
```

Then run MLLM-assisted label pre-correction:

```bash
python TNDC_mod_labels_mllm.py --dataset_name cifar10 --noise_mode idn --noise_ratio 0.2 --data_root ./datasets/cifar-10-batches-py --feature_dir ./saved_features/cifar10_features_no_aug.pth --image_dir ./datasets/cifar10_images/train --mllm_path ./pretrained/Qwen2.5-VL-7B-Instruct --save_dir ./tndc_outputs --seed 42
```

For a reported run, pass `--noise_file <archived-noisy-labels.json>` as well, so the corruption realization matches the archived features and results. Outputs include corrected labels, open-set masks and statistics. `TNDC_mod_labels.py` is a historical **ground-truth oracle diagnostic**, not the MLLM-assisted method.

### 4. Downstream Tasks with TNDC Plugin

The folders `1_CE/` to `6_OT-Filter/` retain the original downstream implementations. Set their dataset and corrected-label paths to the outputs of the matching TNDC run before training; they have method-specific dependencies and are optional for the core pipeline. Paper-specific scripts and artifact mappings are in `reproduction/`.

---

## 🌲 Detail of Our Method:



---

## 😃 Citation

If our work is useful for your research, please consider citing:

```bibtex

```

---

## 📞 Contact

If you have any questions, please feel free to reach out at `fungizhang@gmail.com`.





