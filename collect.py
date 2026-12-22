"""Собирает метрики запусков из logs/<exp>/ в results/summary.json и строит кривые обучения.

Запуск из корня репозитория:
    python3 collect.py baseline max_iters_500 box_target_strong ...
"""

import json
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def last_float(pattern, text):
    found = re.findall(pattern, text)
    return float(found[-1]) if found else None


def curve(log_dir, tag):
    files = [f for f in os.listdir(log_dir) if f.startswith("events.out")]
    acc = EventAccumulator(os.path.join(log_dir, files[0]), size_guidance={"scalars": 0})
    acc.Reload()
    if tag not in acc.Tags()["scalars"]:
        return [], []
    events = acc.Scalars(tag)
    return [e.step for e in events], [e.value for e in events]


def main(names):
    os.makedirs("results", exist_ok=True)
    rows = []
    for name in names:
        log_dir = os.path.join("logs", name)
        train = open(os.path.join(log_dir, "train.log")).read()
        infer = open(os.path.join(log_dir, "inference.log")).read()
        sr = re.search(r"success rate = (\d+)/(\d+)", infer)
        grasp = re.search(r"захватов (\d+)/(\d+)", infer)
        rows.append({
            "exp_name": name,
            "mean_reward": last_float(r"Mean reward:\s+([-\d.]+)", train),
            "train_time_s": last_float(r"Обучение завершено за (\d+) с", train),
            "sr": int(sr.group(1)) if sr else None,
            "episodes": int(sr.group(2)) if sr else None,
            "grasps": int(grasp.group(1)) if grasp else None,
            "inference_mean_reward": last_float(r"средняя награда ([-\d.]+)", infer),
            "checkpoint": re.search(r"Загрузка чекпоинта: (\S+)", infer).group(1),
        })
    with open("results/summary.json", "w") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for name in names:
        steps, values = curve(os.path.join("logs", name), "Training/mean_reward")
        axes[0].plot(steps, values, label=name, linewidth=1.2)
        steps, values = curve(os.path.join("logs", name), "Episode/box_target")
        axes[1].plot(steps, values, label=name, linewidth=1.2)
    axes[0].set_title("mean_reward по итерациям")
    axes[1].set_title("компонента box_target за эпизод")
    for ax in axes:
        ax.set_xlabel("итерация")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("results/learning_curves.png", dpi=130)

    for row in rows:
        print(row)


if __name__ == "__main__":
    main(sys.argv[1:])
