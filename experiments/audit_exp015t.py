"""Exploratory paired audit of local reaction vs prediction loss after repeat switches."""
import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from math import fsum, isfinite
from pathlib import Path

from exp015t import SEEDS, MODES, METHODS, ARCH, j, switches, require

# +/- 1e-10 MSE is a numerical tie. See OBSERVERS.md for interpretation.
ORDER = ("more", "same", "less")
OUTCOMES = ("better", "tied", "worse")


def plot(groups, path):
    """Dependency-free scatter plot. Every point compares one matched seed."""
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="688" viewBox="0 0 1080 688">',
             '<title>Ускорение и точность прогноза в EXP-015T</title>',
             '<rect width="1080" height="688" fill="#ffffff"/>',
             '<g font-family="DejaVu Sans, Arial, sans-serif" fill="#142e44">']

    def label(x, y, body, size=16, color="#183449", weight=400, anchor="start"):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                     f'font-weight="{weight}" text-anchor="{anchor}">{body}</text>')

    def x(v):
        return 95 + 9.4*v

    def y(v):
        return 505 - 13*v

    label(38, 42, "Когда ускорение улучшает прогноз", 30, weight=700)
    label(38, 76, "Одна точка — одна парная траектория. Сравнение с исходной схемой при том же ритме.", 17)
    label(38, 117, "Снижение ошибки прогноза, %", 17, weight=700)
    parts.append('<rect x="95" y="505" width="940" height="65" fill="#fff1e9"/>')
    for v in range(-5, 26, 5):
        color = "#485f72" if v == 0 else "#d7e1e9"
        parts.append(f'<path d="M95 {y(v)}h940" stroke="{color}" stroke-width="1.5"/>')
        label(76, y(v)+6, str(v).replace("-", "−"), 16, anchor="end")
    for v in range(0, 101, 20):
        parts.append(f'<path d="M{x(v)} 180v390" stroke="#dee6ec"/>')
        label(x(v), 596, v, anchor="middle")
    for mode, color, col in [("p20", "#3852b5", 95), ("p25", "#007669", 584)]:
        pts = groups[mode]
        better = sum(effect == "better" for _, _, effect in pts)
        worse = sum(effect == "worse" for _, _, effect in pts)
        label(col, 155, f"{mode[1:]} шагов    /    точнее {better}    ·    хуже {worse}", 19, color, 700)
        parts.append(f'<g fill="{color}" fill-opacity=".72" stroke="#ffffff" stroke-width=".7">')
        for dx, dy, _ in pts:
            require(0 <= dx <= 100 and -5 <= dy <= 25, "point outside plot")
            parts.append(f'<circle cx="{x(dx):.2f}" cy="{y(dy):.2f}" r="4.3"/>')
        parts.append('</g>')
    label(1018, 544, "Ошибка выросла", 16, "#974417", 600, "end")
    label(565, 630, "Прирост охвата улучшившихся каналов, п. п.", 18, weight=700, anchor="middle")
    label(38, 667, "EXP-015T    /    Исходный контраст    ·    Первые 16 шагов после повторных смен", 15, "#526578")
    parts.append('</g></svg>')
    with path.open("x", encoding="utf-8", newline="") as stream:
        stream.write("\n".join(parts) + "\n")


def audit(raw, out, figure):
    groups = {"p20": [], "p25": []}
    expected = dict(line.split()[::-1] for line in (ARCH/"OUTPUTS.sha256").read_text().splitlines())
    require(hashlib.sha256(raw.read_bytes()).hexdigest() == expected["events.csv"], "replay identity")
    records = defaultdict(list)
    with raw.open(newline="") as src:
        for r in csv.DictReader(src):
            key = (r["mode"], r["level"], int(r["seed"]), r["method"])
            records[key].append((int(r["step"]), int(r["hit"]), float(r["early"])))

    with out.open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["mode","level","seeds",*[f"{h}_{y}" for h in ORDER for y in OUTCOMES],
                         "example_seed","old_hits","both_hits","targets","old_mse","both_mse"])
        for level in j.LEVELS:
            for mode in MODES:
                if mode == "stable":
                    continue
                tally = Counter()
                example = [""]*6
                for seed in SEEDS:
                    times = switches(seed, mode).tolist()
                    arms = []
                    for method in METHODS[1:]:
                        seq = records.pop((mode, level, seed, method))
                        require([t for t, _, _ in seq] == times, "paired times")
                        require(all(0 <= h <= 4 and isfinite(v) and v >= 0 for _, h, v in seq), "values")
                        total = sum(h for _, h, _ in seq[1:])
                        mse = fsum(v for _, _, v in seq[1:]) / (16*(len(seq)-1))
                        arms.append((total, mse))
                    (h0, e0), (h1, e1) = arms
                    direction = "more" if h1 > h0 else "less" if h1 < h0 else "same"
                    effect = "tied" if abs(e1-e0) <= 1e-10 else "better" if e1 < e0 else "worse"
                    if level == "original" and mode in groups:
                        groups[mode].append((100*(h1-h0)/(4*(len(times)-1)), 100*(1-e1/e0), effect))
                    tally[direction, effect] += 1
                    if direction == "more" and effect == "worse" and not example[0]:
                        example = [seed, h0, h1, 4*(len(times)-1), e0, e1]
                require(sum(tally.values()) == len(SEEDS), "trajectory total")
                writer.writerow([mode,level,len(SEEDS),*[tally[h,y] for h in ORDER for y in OUTCOMES],
                                 *example])
    require(not records, "unused event rows")
    if figure:
        plot(groups, figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("events", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    audit(args.events, args.out, args.figure)
