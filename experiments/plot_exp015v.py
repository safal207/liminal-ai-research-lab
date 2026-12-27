"""Generate the Russian figure from the archived comparisons and exploratory bands."""
import argparse
import csv
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results/exp015v"
INK, GRAY, LINE = "#102E43", "#465F72", "#D5E0E7"
BLUE, TEAL, RED = "#235899", "#067665", "#B44222"


def table(path):
    with path.open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def make(folder, output):
    scores = {r["control"]: r for r in table(folder/"scores.csv")
              if (r["mode"], r["level"], r["window"]) == ("p20","original","repeat_loss")}
    bands = table(folder/"bands.csv")
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="704" viewBox="0 0 1040 704" role="img">',
           '<title>Порядок голосов и вклад быстрой памяти в ошибку LIMINAL</title>',
           '<desc>Все три интервала пересекают ноль. Высокий вес быстрой памяти связан с большей частью потерь в покое и выигрыша после смен.</desc>',
           '<rect width="1040" height="704" fill="#ffffff"/>',
           '<g font-family="DejaVu Sans, Arial, sans-serif">']

    def label(x,y,msg,sz=17,col=INK,bold=False,anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{sz}" '
                   f'font-weight="{700 if bold else 400}" fill="{col}">{escape(msg)}</text>')

    def line(x1,y1,x2,y2,c=LINE,width=1,dash="none"):
        svg.append(f'<line x1="{x1:.2f}" x2="{x2:.2f}" y1="{y1}" y2="{y2}" '
                   f'stroke="{c}" stroke-width="{width}" stroke-dasharray="{dash}"/>')

    def fmt(x,n=2):
        return f"{x:.{n}f}".replace(".",",").replace("-","−")

    label(36,36,"LIMINAL    /    EXP-015V",15,BLUE,True)
    label(1003,36,"160 парных траекторий   ·   исходный контраст",15,GRAY,False,"end")
    label(36,82,"Помог ли порядок голосований?",30,INK,True)
    label(36,115,"Выигрыш в точности прогноза после повторных смен каждые 20 шагов, % снижения MSE",18,GRAY)
    def pos(x):
        return 355+(x+.08)*2520

    label(36,164,"С чем сравниваем",16,GRAY,True)
    label(1000,164,"Выигрыш",16,GRAY,True,"end")
    for x in (-.05,0,.05,.10):
        line(pos(x),177,pos(x),317,TEAL if x==.10 else (GRAY if x==0 else LINE),
             2 if x in (0,.1) else 1,"6 4" if x==.10 else "none")
        text = f"порог +{fmt(x)}" if x==.10 else ("0" if x==0 else fmt(x))
        label(pos(x),164,text,15,TEAL if x==.10 else GRAY,x in (0,.1),"middle")
    for i,(k,name) in enumerate((("counts","Частоты за 32 шага"),("recent","Частоты за 32 и 6 шагов"),
                                 ("shuffled","Перемешанная история"))):
        y = 201+47*i
        row = scores[k]
        lo,mid,hi = (float(row[s]) for s in ("low_pct","gain_pct","high_pct"))
        label(36,y+6,name,18)
        line(pos(lo),y,pos(hi),y,BLUE,4)
        for x in (lo,hi):
            line(pos(x),y-6,pos(x),y+6,BLUE,2)
        svg.append(f'<circle cx="{pos(mid):.2f}" cy="{y}" r="7" stroke="white" stroke-width="2" fill="{BLUE}"/>')
        label(1000,y+6,("+" if mid>0 else "")+fmt(mid,3)+"%",18,BLUE,True,"end")
    label(36,350,"Точки показывают оценку эффекта. Все три 95%-х интервала включают ноль.",17,GRAY)
    line(36,377,1003,377)
    label(36,422,"Когда вес быстрой памяти превышал 75%",25,INK,True)
    for x,mode,window,title,color,metric in (
            (36,"stable","full","Стабильная среда",RED,"Доля лишней ошибки"),
            (552,"p20","repeat_loss","После смены условий",TEAL,"Доля выигрыша")):
        selected = [r for r in bands if r["mode"]==mode and r["window"]==window]
        top = next(r for r in selected if r["alpha_band"]=="0.75_to_1")
        share = 100*float(top["excess_pp"])/sum(float(r["excess_pp"]) for r in selected)
        label(x,468,title,20,color,True)
        for y,key,val,c in ((508,"Доля шагов",float(top["step_pct"]),GRAY),(577,metric,share,color)):
            label(x,y,key,17)
            label(x+450,y,fmt(val)+"%",18,c,True,"end")
            line(x,y+21,x+450,y+21,"#E7EFF3",12)
            line(x,y+21,x+4.5*val,y+21,c,12)
    line(520,449,520,617)
    label(36,652,"Вклад рассчитан в общей разнице сумм квадратов ошибок между flow и базой global_both.",16,GRAY)
    label(36,678,"Разбиение по весу выполнено после оценки. Оно не проверяет эффект ограничения веса.",16,GRAY)
    svg.extend(["</g>","</svg>"])
    output.write_text("\n".join(svg)+"\n",encoding="utf-8")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--folder",type=Path,default=ROOT)
    args = p.parse_args()
    make(args.folder,args.out)
