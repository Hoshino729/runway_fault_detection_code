"""Build the video manifest (metadata table) for the catwalk dataset."""
import os, glob, cv2
import pandas as pd
from gaitlib import BASE

ROOT = os.environ.get("RUNWAY_VIDEOS", os.path.join(BASE, "videos"))   # folder with the raw videos
OUT = os.path.join(BASE, "data", "manifest.csv")

# Keys below are the Chinese folder names in the raw dataset; values are the English labels used in the paper.
STYLE_EN = {"一字步": "one-line", "丁字步": "T-step", "休闲步": "casual", "基础步": "basic",
            "礼服步": "gown", "常规步": "regular"}
ERROR_EN = {"内八": "in-toeing", "外八": "out-toeing", "含胸驼背": "slouching",
            "外八+步伐过大": "out-toeing+overstride", "步伐过小": "understride",
            "高低肩": "uneven-shoulders", "高低肩晃肩": "uneven+swaying-shoulders",
            "塌腰翘臀": "sway-back", "步伐过大": "overstride", "耸肩歪头": "shrug+head-tilt"}
STATIC_EN = {"90度转身": "turn-90", "180度转身": "turn-180", "270度转身": "turn-270", "台前pose": "front-pose"}


def build():
    rows = []
    files = sorted(f for f in glob.glob(os.path.join(ROOT, "**", "*.*"), recursive=True)
                   if f.lower().endswith(".mp4"))
    for i, f in enumerate(files):
        rel = os.path.relpath(f, ROOT)
        parts = rel.split(os.sep)
        name = os.path.splitext(parts[-1])[0]
        subject = "F" if parts[0] == "女生" else "M"
        cap = cv2.VideoCapture(f)
        fps = cap.get(cv2.CAP_PROP_FPS)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, fr = cap.read()
        h, w = fr.shape[:2]
        cap.release()
        r = dict(vid=f"{subject}{i:02d}", rel=rel, subject=subject, fps=round(fps, 3), n_frames=n,
                 height=h, width=w, name_cn=name)
        if parts[1] == "错误动作":
            r.update(kind="error", label=ERROR_EN[name], view=0, style="")
        elif parts[2] == "定点":
            r.update(kind="static", label=STATIC_EN[name], view=0, style="")
        else:
            style = "formal" if (subject == "M" and name == "礼服步") else STYLE_EN[name]
            r.update(kind="walk", label="correct", view=int(parts[3].replace("°", "")), style=style)
        # camera: male error clips come from a different device (HEVC, 30 fps, wide FOV)
        r["camera"] = "B" if (subject == "M" and r["kind"] == "error") else "A"
        rows.append(r)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    return df


if __name__ == "__main__":
    df = build()
    pd.set_option("display.width", 200)
    print(df[["vid", "subject", "kind", "label", "style", "view", "fps", "n_frames", "height", "width", "camera"]].to_string())
