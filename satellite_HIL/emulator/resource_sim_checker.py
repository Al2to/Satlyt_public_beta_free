import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("debug_lean.csv.gz")

cols = [
    "self_cpu_load", "self_compute_queue",
    "cand_cpu_load", "cand_compute_queue"
]

print(df[cols].describe())


ep = 0
node = "sat-02"

# rows where this node is the decision-maker
d = df[(df.episode == ep) & (df.src == node)]

# average per tick (multiple decisions per tick)
by_tick = d.groupby("tick_idx")["self_compute_queue"].mean()

by_tick.plot(title=f"{node} compute_queue over time (episode {ep})")
plt.xlabel("tick")
plt.ylabel("compute_queue")
plt.show()


print(df["self_health_bad"].value_counts())
print(df["cand_health_bad"].value_counts())


chosen = df[df.label == 1]
not_chosen = df[df.label == 0]

for col in ["cand_cpu_load", "cand_compute_queue"]:
    print(col)
    print(" chosen mean:", chosen[col].mean())
    print(" not chosen mean:", not_chosen[col].mean())