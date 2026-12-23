"""Собирает README.md из results/summary.json и results/notes.json.

Запуск из корня репозитория после collect.py:
    python3 make_readme.py
"""

import json

rows = {r["exp_name"]: r for r in json.load(open("results/summary.json"))}
notes = json.load(open("results/notes.json"))
base = rows["baseline"]


def delta(value, ref):
    diff = value - ref
    pct = f" ({diff / ref * 100:+.0f}%)" if ref else ""
    return f"{diff:+.1f}{pct}"


def cell_code(exp):
    return f"`{exp['code']}`" if exp["code"] != "—" else "—"


lines = [f"# {notes['title']}", "", notes["intro"], ""]

lines += ["## Где лежат параметры (урок 2)", "",
          "| Параметр | Группа | Где задаётся | Значение по умолчанию |",
          "| --- | --- | --- | --- |"]
for p in notes["params"]:
    lines.append(f"| `{p[0]}` | {p[1]} | {p[2]} | {p[3]} |")
lines.append("")

lines += ["## Условия запусков", "", notes["setup"], ""]

lines += ["## Сводная таблица", "",
          "| Эксперимент | Изменения в коде | Команда запуска | `mean_reward` | SR (k/10) | Δ `mean_reward` | Δ SR | Время | Поведение |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
for exp in notes["experiments"]:
    r = rows[exp["name"]]
    is_base = exp["name"] == "baseline"
    d_reward = "—" if is_base else delta(r["mean_reward"], base["mean_reward"])
    d_sr = "—" if is_base else f"{r['sr'] - base['sr']:+d}"
    lines.append(
        f"| {exp['name']} | {cell_code(exp)} | `{exp['command']}` | {r['mean_reward']:.1f} | {r['sr']}/10 "
        f"| {d_reward} | {d_sr} "
        f"| {r['train_time_s'] / 60:.0f} мин | {exp['behavior']} |")
lines += ["", "`mean_reward` — значение на последней итерации обучения; SR — `inference.py --episodes 10` на последнем чекпоинте.",
          "Захваты (куб выше 0,2 м): " + ", ".join(f"{e['name']} {rows[e['name']]['grasps']}/10" for e in notes["experiments"]) + ".", ""]

lines += ["![Кривые обучения](results/learning_curves.png)", ""]

for section in notes["sections"]:
    lines += [f"## {section['title']}", "", section["text"], ""]

lines += ["## Воспроизведение", "", "```bash", *notes["reproduce"], "```", "",
          "Логи, конфиги, TensorBoard-файлы, последний чекпоинт и видео инференса каждого запуска лежат в `logs/<exp_name>/`.", ""]

open("README.md", "w").write("\n".join(lines))
print("README.md записан")
