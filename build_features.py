"""Stride-level indicator table for all walking / error videos."""
import os, sys
import numpy as np
import pandas as pd
import gaitlib as g

src = sys.argv[1] if len(sys.argv) > 1 else "pose_mp"
man = pd.read_csv(os.path.join(g.BASE, "data", "manifest.csv"))
man = man[man.kind != "static"].fillna({"style": ""})
rows = []
for r in man.itertuples():
    p = os.path.join(g.BASE, "data", src, f"{r.vid}.npz")
    if not os.path.exists(p):
        print("missing", r.vid)
        continue
    rs = g.video_strides(r.vid, r._asdict(), src=src)
    rows += rs
    print(r.vid, r.label, r.style, r.view, len(rs), flush=True)
df = pd.DataFrame(rows)
out = os.path.join(g.BASE, "data", f"strides_{src}.csv")
df.to_csv(out, index=False)
print(df.groupby(["subject", "kind", "view"]).size())
print("saved", out, df.shape)
