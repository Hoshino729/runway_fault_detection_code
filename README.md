# Training-Free, Explainable Detection of Runway Walking Faults: Code

Code for the article "Training-Free, Explainable Detection of Runway Walking Faults from a Single
Frontal Video Using Interpretable Kinematic Channels and Dynamic Time Warping".

## Description

The method detects and explains runway (catwalk) walking faults of a trainee from one frontal
smartphone video. It needs only the trainee's own correct walking as a reference and has no
trainable parameters:

1. 2D keypoints are estimated with RTMPose-m and smoothed with an adaptive filter.
2. The walk is cut into strides, and every stride is described by 11 interpretable frontal-plane
   channels, such as knee angles, foot angles, shoulder tilt, and head roll.
3. Each test stride is compared with its nearest correct reference stride by multichannel dynamic
   time warping (DTW). A threshold estimated from the correct strides alone turns the distance
   into an anomaly index.
4. The DTW path shows which body region deviates and in which phase of the gait cycle.

This package contains the code of the method, the re-implemented comparators, and every experiment
of the article. Plotting code is not included.

## Dataset Information

The data were recorded from two participants, one female and one male, walking toward and away
from a smartphone on a runway. The analysis uses 23 frontal clips:

| Participant | Correct clips (one walking style each) | Fault clips |
|---|---|---|
| Female | 5 | 7 |
| Male | 3 | 8 |

The faults are in-toeing, out-toeing, out-toeing with overstride, understride, overstride,
uneven shoulders, uneven and swaying shoulders, shrug with head tilt, slouching, and sway-back.

The raw data are provided separately in two files, `runway_fault_detection_raw_data_part1.zip` and
`runway_fault_detection_raw_data_part2.zip`, which together contain:

- the table of clips;
- the 2D keypoints of every frame from five pose estimators, as CSV files;
- the stride tables;
- the result files reported in the article.

The raw videos are not shared, because they show identifiable participants. The README of the raw
data file describes every file and column.

## Code Information

| File | Content |
|---|---|
| `extract_mediapipe.py`, `extract_rtmpose.py` | 2D keypoint extraction from the videos |
| `gaitlib.py` | Loading of keypoints, resampling, walking segmentation, heel strikes, strides, stride-level indicators |
| `build_features.py` | Writes the stride table of one keypoint source |
| **`od.py`** | **Proposed method:** adaptive filter (`f_adaptive`), kinematic channels (`channels_from_img`, channel set `ext11v2`), nearest-reference multichannel DTW, reference-only threshold and leave-one-correct-clip-out evaluation (`run_loco`), region explanation (`dtw_attr`, `localisation`), and evaluation metrics |
| `ccdtw.py` | Per-frame DTW cost for the temporal explanation (`dtw_frame_cost`); the rest of the file is a candidate extension that was not adopted |
| `bench_models.py` | The comparators, re-implemented from the original papers |
| `innov.py`, `nbdtw.py` | Candidate extensions that were not adopted |
| `pe_*.py` | Experiments, listed under "Usage Instructions" |
| `run_all.py` | Runs the experiments with the settings used in the article |
| `requirements.txt` | Python packages |

## Usage Instructions

1. Install the requirements (see "Requirements").
2. Unzip both raw data files into the same folder. This gives the folder
   `runway_fault_detection_raw_data` with the subfolders `data` and `reference_results`.
3. Set the environment variable `RUNWAY_BASE` to the unzipped raw data folder. Results are written
   to `RUNWAY_BASE/results/paper`. On Windows: `set RUNWAY_BASE=C:\path\to\runway_fault_detection_raw_data`.
   On Linux or macOS: `export RUNWAY_BASE=/path/to/runway_fault_detection_raw_data`.
4. Run the experiments:

       python run_all.py              # list all steps and their commands
       python run_all.py main         # main result (Table 4), about one minute
       python run_all.py all          # all experiments that do not need the raw videos

5. Compare the new files in `results/paper` with the files in `reference_results`. The README of
   the raw data file lists which file belongs to which table or figure.

Use `run_all.py` rather than calling the scripts directly. It sets the keypoint filter through the
environment variable `OD_FILTER`: `adaptive` for the proposed method, and `zerophase` (a fixed 6 Hz
low-pass filter) for the experiments that use the fixed filter.

| Step | Scripts | Results in the article |
|---|---|---|
| `main` | `pe_main.py` | Table 4 |
| `backbones` | `pe_backbones.py` | Table 5, Figure 9, region explanation of the real fault clips |
| `benchmark` | `pe_benchmark.py`, `pe_cd.py`, `pe_female_stats.py` | Table 6, Figures 10 to 12 |
| `explanation` | `pe_xai.py` | Figure 15 |
| `sensitivity` | `pe_sensitivity.py` | Table 7, Figure 16 |
| `robustness` | `pe_robustness.py`, `pe_camera.py` | Figures 17 and 18, agreement of heel strikes |
| `ablation` | `pe_ablation.py` | Table A2 |
| `extensions` | `pe_components.py`, `pe_components2.py`, `pe_rejected.py` | Table A3, Section 4.6 |
| `keypoints` | `extract_mediapipe.py`, `extract_rtmpose.py`, `build_features.py` | Keypoints and stride tables |
| `runtime` | `pe_runtime.py` | Runtime |

The steps `keypoints` and `runtime` need the raw videos, which are not shared. To apply the method
to other recordings, put the videos in a folder, set `RUNWAY_VIDEOS` to it, write
`data/manifest.csv` as described in the README of the raw data file, and run
`python run_all.py keypoints`. The extraction scripts write `.npz` files with the same arrays as the
CSV keypoint files; the code reads either format.

## Requirements

- Python 3.8. The results of the article were produced on Windows 11 with the package versions in
  `requirements.txt`: numpy 1.24.3, pandas 2.0.3, scipy 1.10.1, scikit-learn 1.3.2, numba 0.58.1,
  statsmodels 0.14.1, and torch 2.4.1.
- Install them with `pip install -r requirements.txt`.
- The proposed method runs on a CPU. The deep comparators use an NVIDIA GPU if one is available;
  the article used an RTX 3060 Laptop GPU.
- Keypoint extraction and the runtime measurement also need mediapipe 0.10.9, onnxruntime 1.19.2,
  opencv-python, and the following third-party files, which are not included:
  - rtmlib, version 0.0.16 (https://github.com/Tau-J/rtmlib), in `RUNWAY_BASE/third_party/rtmlib`;
  - the RTMPose Halpe-26 weights. Download the two archives below and save the `end2end.onnx` file
    of each one in `RUNWAY_BASE/third_party/models` under the name given:
    - `rtmpose-m_halpe26_256x192.onnx`:
      https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.zip
    - `rtmpose-x_halpe26_384x288.onnx`:
      https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.zip

## Methodology

1. **Keypoints.** RTMPose-m (Halpe-26 keypoints) is the main pose estimator; RTMPose-x and the Lite,
   Full, and Heavy versions of MediaPipe Pose are used for comparison. All keypoints are mapped to
   the 33-point MediaPipe layout.
2. **Preprocessing.** Keypoints are resampled to 25 Hz; short gaps are filled by linear
   interpolation, and left-right swaps of the leg keypoints are corrected. For the channels, every
   coordinate is filtered by a zero-phase Butterworth filter whose cut-off is selected by Winter's
   residual analysis and clipped to 2 to 10 Hz.
3. **Strides.** Walking passes are detected from the alternating motion of the ankles and split at
   turns into approach and depart passes. Heel strikes are found from the antero-posterior
   inter-ankle signal. A stride runs from one left heel strike to the next.
4. **Channels.** Every stride is described by 11 frontal-plane channels covering the lower limb,
   trunk and pelvis, shoulders, and head and neck.
5. **Detection.** The channels are z-normalized with the reference statistics. A test stride is
   scored by its DTW distance to the nearest correct reference stride of the same walking
   direction. The threshold is the 95th percentile of the distances of reference strides to the
   nearest reference stride of another clip. The anomaly index is the distance divided by the
   threshold, and a stride is flagged when the index exceeds 1.
6. **Explanation.** The squared channel differences along the DTW path, standardized against
   correct-versus-correct alignments, give the deviating body region; the per-frame cost gives the
   gait phase.
7. **Evaluation.** Leave-one-correct-clip-out cross-validation: each correct clip, and therefore
   each walking style, is held out once. The main metric is the stride-level AUROC with a
   pass-level cluster bootstrap 95% confidence interval.

Implementation details:

- **Distance.** `od._dtw` finds the warping path with the lowest total cost and then divides this
  cost by the length of the path. It uses no warping window, except in one ablation variant.
- **Filtering.** Walking passes, heel strikes, and the stride-level indicators are computed from
  keypoints filtered at a fixed 6 Hz. The adaptive filter is applied to the keypoints from which the
  channels and the raw-skeleton inputs of the comparators are computed.
- **Strides.** Strides are kept if they last 0.6 to 2.0 s and contain exactly one right heel strike.
- **Body height** is measured as the distance between the mid-shoulder and mid-ankle points
  (`gaitlib.body_height_px`).
- **Randomness.** The deep comparators use three fixed seeds, and their scores are averaged. GPU
  operations are not fully deterministic, so their AUROCs can change slightly between runs. For the
  article, the female results were taken from a second run of the benchmark, which also saved the
  results of every cell. Between the two runs, the female AUROC changed from 0.742 to 0.749 for
  STG-NF and by less than 0.001 for the ST-GCN autoencoder; the other comparators did not change
  at four decimals.
- **Explanation experiment.** Its autoencoder is trained on the GPU with a single seed. In a rerun,
  only its reconstruction-error results for the male participant changed (for example, the
  full-cycle region accuracy went from 0.817 to 0.842). Which differences from the proposed method
  were significant at p < 0.05 did not change. The results of the proposed method were identical.
- **USAD.** `pe_benchmark.py` runs three USAD settings. The article reports the one with the highest
  AUROC (alpha = 1, beta = 0), and `pe_cd.py` and `pe_female_stats.py` leave out the other two.

## Citations

If you use this code or the data, please cite the article:

Sun L, Li S, Jin S, Zhang T, Ding W, Peng F. Training-free, explainable detection of runway walking
faults from a single frontal video using interpretable kinematic channels and dynamic time warping.
Manuscript under review.

Third-party models and tools used by the code:

- Jiang T, Lu P, Zhang L, Ma N, Han R, Lyu C, Li Y, Chen K. RTMPose: Real-time multi-person pose
  estimation based on MMPose. arXiv:2303.07399, 2023.
- Bazarevsky V, Grishchenko I, Raveendran K, Zhu T, Zhang F, Grundmann M. BlazePose: On-device
  real-time body pose tracking. arXiv:2006.10204, 2020.
- Fang H-S, Li J, Tang H, Xu C, Zhu H, Xiu Y, Li Y-L, Lu C. AlphaPose: Whole-body regional
  multi-person pose estimation and tracking in real-time. IEEE Transactions on Pattern Analysis and
  Machine Intelligence 45(6):7157-7173, 2023 (Halpe-26 keypoints).
- rtmlib: https://github.com/Tau-J/rtmlib

The references of the re-implemented comparators are given in `bench_models.py` and in the article.

## License & Contribution Guidelines

The code is released under the MIT License (see `LICENSE`). The third-party tools and model
weights listed above keep their own licenses and are not part of this package.

This package archives the code of the article. Questions and bug reports are welcome and can be
sent to the corresponding authors of the article.
