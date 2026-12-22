import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("episode", type=Path)
parser.add_argument("--output", default="episode_frames.png")
args = parser.parse_args()

with np.load(args.episode) as data:
    obs = data["obs"]
    actions = data["actions"]
    print("obs:", obs.shape, obs.dtype)
    print("actions:", actions.shape, actions.dtype)
    print("success:", data["success"].item())

indices = np.linspace(0, len(actions) - 1, 4, dtype=int)
fig, axes = plt.subplots(1, 4, figsize=(16, 5))

for ax, index in zip(axes, indices):
    ax.imshow(obs[index])
    ax.set_title(f"Step {index}")
    values = actions[index]
    label = (
        np.array2string(values[:4], precision=3, floatmode="fixed")
        + "\n"
        + np.array2string(values[4:], precision=3, floatmode="fixed")
    )
    ax.set_xlabel(label, fontsize=9, family="monospace")
    ax.set_xticks([])
    ax.set_yticks([])
    print(f"Шаг {index}: {values}")

fig.tight_layout()
fig.savefig(args.output, dpi=150)
plt.close(fig)
print("Изображение сохранено:", args.output)
