"""Exploratory accounting of the primary contrast by the lone voter."""
import argparse
from pathlib import Path
import numpy as np
from analyze_exp015u import read, DRAW
from exp015u import STATS, GROUPS, SEEDS, require


def decompose(raw):
    data = read(raw/"contexts.csv", "group", STATS)
    c = data[(data["mode"] == "p20") & (data["level"] == "original")].reshape(4,-1)
    require((c["group"] == np.array(GROUPS)[:,None]).all(), "group IDs")
    require((c["seed"] == SEEDS).all(), "pairing")
    steps = c["repeat_steps"].sum(1)
    require(steps.sum() == 160*304, "window support")
    # Same denominator for every contribution. These signed parts add exactly.
    denominator = c["repeat_pooled"].sum(0)
    delta = c["repeat_pooled"] - c["repeat_council"]
    require((delta[3] == 0).all(), "consensus")
    parts = np.vstack([delta[:3],delta.sum(0)])
    effect = 100*parts.sum(1)/denominator.sum()
    paired = 100*parts[:, DRAW].sum(2)/denominator[DRAW].sum(1)
    limits = np.quantile(paired, [.025,.975], axis=1)
    require(np.allclose(paired[:3].sum(0), paired[3], rtol=0, atol=1e-10), "additivity")
    return steps, effect, limits


def chart(steps, effect, limits, target):
    blue, teal, dim = "#14324b", "#007267", "#465f74"
    elements = ['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="570" viewBox="0 0 1080 570">',
                '<title>EXP-015U. Вклад трёх видов разногласий в изменение ошибки</title>',
                '<rect width="1080" height="570" fill="white"/>',
                '<g font-family="DejaVu Sans, Arial, sans-serif">']

    def label(x,y,body,size=16,color=blue,bold=400,anchor="start"):
        elements.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                        f'fill="{color}" font-weight="{bold}">{body}</text>')

    def line(x1,y1,x2,y2,color="#d8e2eb",width=1):
        elements.append(f'<path d="M{x1:.2f} {y1}L{x2:.2f} {y2}" stroke="{color}" stroke-width="{width}"/>')

    def pos(v):
        return 445 + v*450

    def fmt(v):
        return f"{v:+.3f}".replace(".",",").replace("-", "−")

    label(38,45,"В каких спорах снизилась ошибка прогноза",29,blue,700)
    label(38,80,"Сравнение с общей историей доверия · смены каждые 20 шагов · исходный контраст",18,dim)
    label(38,130,"В меньшинстве",16,dim,600)
    label(316,130,"Шагов",16,dim,600,"end")
    label(625,130,"Вклад в снижение MSE, п. п.",16,dim,600,"middle")
    label(1038,130,"Оценка",16,dim,600,"end")
    elements.append('<rect x="22" y="350" width="1036" height="63" rx="8" fill="#ecf6f5"/>')
    for val in [-.2,0,.2,.4,.6,.8,1]:
        line(pos(val),150,pos(val),416,dim if val == 0 else "#d8e2eb",1.6 if val == 0 else 1)
        label(pos(val),442,str(val).replace(".",",").replace("-","−"),15,dim,400,"middle")
    labels = ["Внутренний","Внешний","На границе","Все споры"]
    for k, y in enumerate([178,246,314,381]):
        n = steps[k] if k < 3 else steps[:3].sum()
        v = effect[k]
        a, b = limits[:,k]
        require(-.2 <= a <= v <= b <= 1, "plotted range")
        color = teal if k in (1,3) else blue
        w = 700 if k==3 else 500
        label(38,y+6,labels[k],18,color,w)
        label(316,y+6,f"{n:,}".replace(","," "),18,color,w,"end")
        line(pos(a),y,pos(b),y,color,3)
        for end in (a,b):
            line(pos(end),y-6,pos(end),y+6,color,2)
        elements.append(f'<circle cx="{pos(v):.2f}" cy="{y}" r="7" stroke="white" stroke-width="1.5" fill="{color}"/>')
        label(1038,y+6,fmt(v),20,color,700,"end")
    label(38,484,"Точки показывают вклад в общий выигрыш. Линии — 95% интервалы по 160 траекториям.",16,dim)
    agree = f"{steps[3]:,}".replace(","," ")
    label(38,513,f"Ещё {agree} шагов были единогласными. На них прогнозы обеих схем совпали.",16,dim)
    label(38,545,"EXP-015U    /    Первые 16 шагов после повторных смен    /    Дополнительный анализ",15,dim)
    elements.append('</g></svg>')
    with target.open("x", encoding="utf-8", newline="") as out:
        out.write("\n".join(elements)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("svg", type=Path)
    args = p.parse_args()
    steps, effect, limits = decompose(args.raw)
    print("Repeat steps",steps)
    print(np.column_stack((effect,limits.T)))
    chart(steps,effect,limits,args.svg)
