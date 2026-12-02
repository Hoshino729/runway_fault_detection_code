"""Run the experiments of the paper with the settings used for the reported results.

  python run_all.py                  list the steps
  python run_all.py main ablation    run the named steps
  python run_all.py all              run every step except "keypoints" and "runtime",
                                     which need the raw videos and must be run by name

Each command is run with the keypoint filter shown in front of it (environment variable OD_FILTER)."""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NEED_VIDEOS = ("keypoints", "runtime")               # also need rtmlib and the RTMPose weights

# step -> list of (keypoint filter, command, further environment variables)
STEPS = {
    "keypoints": [
        ("", "manifest.py", {}),
        ("", "extract_mediapipe.py 4", {"MP_COMPLEXITY": "2", "FRONTAL_ONLY": "1"}),
        ("", "extract_mediapipe.py 4", {"MP_COMPLEXITY": "1", "FRONTAL_ONLY": "1"}),
        ("", "extract_mediapipe.py 4", {"MP_COMPLEXITY": "0", "FRONTAL_ONLY": "1"}),
        ("", "extract_rtmpose.py 3", {"RTM_VARIANT": "m", "FRONTAL_ONLY": "1"}),
        ("", "extract_rtmpose.py 3", {"RTM_VARIANT": "x", "FRONTAL_ONLY": "1"}),
        ("", "build_features.py pose_rtmm", {}),
        ("", "build_features.py pose_rtm", {}),
        ("", "build_features.py pose_mp", {}),
        ("", "build_features.py pose_mpfull", {}),
        ("", "build_features.py pose_mplite", {}),
    ],
    "main": [("adaptive", "pe_main.py pose_rtmm adaptive", {})],
    "backbones": [
        ("zerophase", "pe_backbones.py", {}),
        ("zerophase", "pe_backbones.py ext11v2 _v2", {}),
        ("adaptive", "pe_backbones.py ext11v2 _v2ad", {}),
    ],
    "benchmark": [
        ("adaptive", "pe_benchmark.py pose_rtmm adaptive", {}),
        ("adaptive", "pe_cd.py pose_rtmm_adaptive", {}),
        ("adaptive", "pe_female_stats.py", {}),
    ],
    "explanation": [("adaptive", "pe_xai.py pose_rtmm adaptive", {})],
    "sensitivity": [("adaptive", "pe_sensitivity.py pose_rtmm ext11v2,orig4 _rtmm_ad", {})],
    "robustness": [
        ("adaptive", "pe_robustness.py pose_rtmm ext11v2", {}),
        ("zerophase", "pe_robustness.py pose_rtmm ext11v2", {}),
        ("adaptive", "pe_camera.py pose_rtmm", {}),
    ],
    "ablation": [("adaptive", "pe_ablation.py pose_rtmm ext11v2", {})],
    "extensions": [
        ("zerophase", "pe_components.py", {}),
        ("zerophase", "pe_components2.py", {}),
        ("zerophase", "pe_rejected.py pose_rtmm zerophase", {}),
    ],
    "runtime": [("zerophase", "pe_runtime.py", {})],
}


def show():
    print(__doc__)
    for name, cmds in STEPS.items():
        print(name)
        for filt, cmd, env in cmds:
            extra = "".join(f"{k}={v} " for k, v in env.items())
            print(f"    {filt or '-':10s} {extra}python {cmd}")


def main():
    names = sys.argv[1:]
    if not names:
        show()
        return
    if names == ["all"]:
        names = [n for n in STEPS if n not in NEED_VIDEOS]
    unknown = [n for n in names if n not in STEPS]
    if unknown:
        sys.exit("unknown step: " + ", ".join(unknown))
    for name in names:
        for filt, cmd, extra in STEPS[name]:
            env = dict(os.environ, **extra)
            env.pop("OD_FILTER", None)
            if filt:
                env["OD_FILTER"] = filt
            print(f"\n=== {name}: {cmd}", flush=True)
            args = cmd.split()
            subprocess.run([sys.executable, os.path.join(HERE, args[0])] + args[1:], env=env, check=True)


if __name__ == "__main__":
    main()
