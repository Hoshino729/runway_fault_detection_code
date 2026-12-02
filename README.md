# Code for "Training-Free, Explainable Detection of Runway Walking Faults from a Single Frontal Video Using Interpretable Kinematic Channels and Dynamic Time Warping"

This package contains the code of the proposed method, the re-implemented comparators, and the
experiments. Plotting code is not included.

**No data are included.** The raw videos show identifiable participants and are not shared. The
scripts need the keypoint files described under "Input data".

## Files

| File | Content |
|---|---|
| `manifest.py` | Builds the table of video clips |
| `extract_mediapipe.py`, `extract_rtmpose.py` | 2D keypoint extraction |
| `gaitlib.py` | Resampling, walking segmentation, heel strikes, strides, stride-level indicators |
| `build_features.py` | Writes the stride table |
| **`od.py`** | **Proposed method:** adaptive filter (`f_adaptive`), kinematic channels (`channels_from_img`, channel set `ext11v2`), nearest-reference multichannel DTW, reference-only threshold and leave-one-correct-clip-out evaluation (`run_loco`), region explanation (`dtw_attr`, `localisation`) |
| `ccdtw.py` | Per-frame DTW cost for the temporal explanation (`dtw_frame_cost`); the rest is a candidate extension that was not adopted |
| `bench_models.py` | Comparators, re-implemented from the original papers |
| `innov.py`, `nbdtw.py` | Candidate extensions that were not adopted |
| `pe_*.py` | Experiments (see below) |
| `run_all.py` | Runs the experiments with the settings used in the paper |

## Setup

The results in the paper were produced with Python 3.8 on Windows 11 and an NVIDIA RTX 3060 Laptop
GPU, using the package versions in `requirements.txt`:

    pip install -r requirements.txt

A GPU is used for the deep comparators if one is available. The proposed method runs on the CPU.

Two environment variables set the folders:

- `RUNWAY_BASE`: the folder that holds `data/`, `results/`, and `third_party/` (default: this folder).
- `RUNWAY_VIDEOS`: the folder with the raw videos (default: `RUNWAY_BASE/videos`).

Only keypoint extraction and the runtime measurement need the following third-party files:

- rtmlib, version 0.0.16 (https://github.com/Tau-J/rtmlib), in `third_party/rtmlib`.
- The RTMPose Halpe-26 weights. Download the two archives below, then save the `end2end.onnx` file
  of each one in `third_party/models` under the name given:
  - `rtmpose-m_halpe26_256x192.onnx`:
    https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.zip
  - `rtmpose-x_halpe26_384x288.onnx`:
    https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.zip

## Input data

**`data/manifest.csv`** has one row per clip:

| Column | Meaning |
|---|---|
| `vid` | Clip ID |
| `rel` | Video path relative to `RUNWAY_VIDEOS` |
| `subject` | `F` or `M` |
| `kind` | `walk` (correct), `error` (fault), or `static` (not analyzed) |
| `label` | `correct`, or the fault name as listed in `od.FAULT_ORDER` |
| `style` | Walking style of a correct clip |
| `view` | Camera angle in degrees; only 0 (frontal) is analyzed |
| `camera` | Recording device |
| `fps`, `n_frames`, `height`, `width` | Video properties |

`manifest.py` derives these columns from the folder and file names of our recordings. For other
recordings, write `manifest.csv` directly.

**`data/<source>/<vid>.npz`** holds the keypoints of one clip. `<source>` is `pose_rtmm` (RTMPose-m,
the main setting), `pose_rtm` (RTMPose-x), or `pose_mp`, `pose_mpfull`, or `pose_mplite` (MediaPipe
Heavy, Full, and Lite). T is the number of frames, and all sources use the 33-point MediaPipe layout:

| Array | Shape | Content |
|---|---|---|
| `img` | (T, 33, 5) | x and y in pixels, relative z, visibility or confidence, presence; NaN if no person was detected |
| `world` | (T, 33, 4) | MediaPipe world coordinates and visibility; NaN for RTMPose |
| `t` | (T,) | Time in seconds |
| `fps` | scalar | Frame rate |
| `size` | (2,) | Image height and width |

**`data/strides_<source>.csv`** is written by `build_features.py <source>`. It has one row per
stride, with the start and end frames at 25 Hz (`_s`, `_e`), the walking direction, the clip
information, and the stride-level indicators. The columns that start with `f_` include the 20
indicators used by the classical detectors.

## Running the experiments

    python run_all.py                  # list all steps and commands
    python run_all.py main             # main result
    python run_all.py all              # everything that does not need the raw videos

To start from the raw videos, first run `python run_all.py keypoints`. Results are written to
`results/paper`. Use `run_all.py` rather than calling the scripts directly: it sets the keypoint
filter (`OD_FILTER`), which is `adaptive` for the final method and `zerophase` (fixed 6 Hz) for the
experiments that use the fixed filter. Without it, scripts that do not take the filter as an
argument use `zerophase`.

| Step | Scripts | Results in the paper |
|---|---|---|
| `main` | `pe_main.py` | Table 4 |
| `backbones` | `pe_backbones.py` | Table 5, Figure 9, region explanation of the real fault clips |
| `benchmark` | `pe_benchmark.py`, `pe_cd.py`, `pe_female_stats.py` | Table 6, Figures 10–12 |
| `explanation` | `pe_xai.py` | Figure 15 |
| `sensitivity` | `pe_sensitivity.py` | Table 7, Figure 16 |
| `robustness` | `pe_robustness.py`, `pe_camera.py` | Figures 17 and 18, agreement of heel strikes |
| `ablation` | `pe_ablation.py` | Table A2 |
| `extensions` | `pe_components.py`, `pe_components2.py`, `pe_rejected.py` | Table A3, Section 4.6 |
| `runtime` | `pe_runtime.py` | Runtime |

## Notes

- **Distance.** `od._dtw` finds the warping path with the lowest total cost and then divides this
  cost by the length of the path. It uses no warping window, except in one ablation variant.
- **Filtering.** Walking segments, heel strikes, and the stride-level indicators are computed from
  keypoints filtered at a fixed 6 Hz. The adaptive filter is applied to the keypoints from which the
  channels and the raw-skeleton inputs are computed.
- **Strides.** Strides are kept if they last 0.6–2.0 s and contain exactly one right heel strike.
- **Body height** is measured as the distance between the mid-shoulder and mid-ankle points
  (`gaitlib.body_height_px`).
- **Randomness.** The deep comparators use three fixed seeds, and their scores are averaged. GPU
  operations are not fully deterministic, so their AUROCs can change slightly between runs. For the
  paper, the female results were taken from a second run of the benchmark, which also saved the
  results of every cell. Between the two runs, the female AUROC changed from 0.742 to 0.749 for
  STG-NF and by less than 0.001 for the ST-GCN autoencoder; the other comparators did not change.
- **Explanation experiment.** Its autoencoder is trained on the GPU with a single seed. In a rerun,
  only its reconstruction-error results for the male participant changed (for example, the
  full-cycle region accuracy went from 0.817 to 0.842). Which differences from the proposed method
  were significant at p < 0.05 did not change. The results of the proposed method were identical.
- **USAD.** `pe_benchmark.py` runs three USAD settings. The paper reports the one with the highest
  AUROC (alpha = 1, beta = 0), and `pe_cd.py` and `pe_female_stats.py` leave out the other two.
