import pandas as pd

df = pd.read_csv("debug_lean.csv.gz")

cols = [
    "self_cpu_load", "self_compute_queue",
    "cand_cpu_load", "cand_compute_queue"
]

print(df[cols].describe())