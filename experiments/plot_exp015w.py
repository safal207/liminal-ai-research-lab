"""Render the descriptive delay and repeated-switch comparison as a standalone SVG."""
import argparse
import csv
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]/"results/exp015w"
INK, GRAY, LINE = "#102D43", "#486073", "#D7E2EA"
BLUE, AMBER, GREEN = "#2557AC", "#BB491B", "#06715F"


def read(path):
    with path.open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))


def draw(src, destination):
    timing = [r for r in read(src/"timing.csv") if r["window"]=="first"]
    score = {r["mode"]:r for r in read(src/"scores.csv")
             if r["level"]=="original" and r["window"]=="repeat_loss" and r["control"]=="flow"}
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="660" viewBox="0 0 1040 660" role="img">',
           '<title>Медленная первая реакция и цена редких смен среды</title>',
           '<desc>Ошибка W в начале первого перехода выше V. При частых повторных сменах разрыв меньше.</desc>',
           '<rect width="1040" height="660" fill="white"/>',
           '<g font-family="DejaVu Sans, Arial, sans-serif">']

    def label(x,y,msg,sz=16,col=INK,bold=False,anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{sz}" '
                   f'font-weight="{700 if bold else 400}" fill="{col}">{escape(msg)}</text>')

    def line(x,y,x2,y2,c=LINE,width=1,dash="none"):
        svg.append(f'<line x1="{x:.2f}" x2="{x2:.2f}" y1="{y:.2f}" y2="{y2:.2f}" '
                   f'stroke="{c}" stroke-width="{width}" stroke-dasharray="{dash}"/>')

    def fmt(x,digits=2):
        return f"{x:.{digits}f}".replace(".",",")

    label(35,34,"LIMINAL    /    EXP-015W",15,BLUE,True)
    label(1005,34,"160 парных траекторий   ·   исходный контраст",15,GRAY,False,"end")
    label(35,81,"Что происходит после смены среды",30,INK,True)
    label(35,119,"Первая смена",20,INK,True)
    label(35,147,"Средняя квадратичная ошибка по шагам",16,GRAY)
    label(565,119,"Повторные смены",20,INK,True)
    label(565,147,"Рост ошибки W относительно V за 16 шагов",16,GRAY)
    line(535,106,535,528)
    x = lambda k: 82+27*k
    y = lambda n: 448-246*n
    for j in range(5):
        h = j*.25
        line(x(0),y(h),x(15),y(h))
        label(68,y(h)+5,fmt(h),14,GRAY,False,"end")
    for title,key,col,p in (("V · поток","v_mse",BLUE,75),("W · последствия","w_mse",AMBER,248)):
        label(p+36,183,title,16,col,True)
        line(p,178,p+26,178,col,4)
        pts = [(x(int(r["offset"])),y(float(r[key]))) for r in timing]
        for (x1,y1),(x2,y2) in zip(pts,pts[1:]):
            line(x1,y1,x2,y2,col,3)
        for cx,cy in pts:
            svg.append(f'<circle cx="{cx}" cy="{cy:.2f}" r="3.6" fill="{col}"/>')
    for k in (0,1,2,3,4,5,7,9,11,13,15):
        label(x(k),473,str(k),14,GRAY,False,"middle")
    label(82,507,"Шаг 0 — момент первой смены",15,GRAY)
    label(565,183,"Период",15,GRAY,True)
    label(1000,183,"Рост MSE",15,GRAY,True,"end")
    scale = lambda z: 662+15*z
    for k in (0,5,10,15):
        line(scale(k),195,scale(k),451)
        label(scale(k),473,f"{k}%",14,GRAY,False,"middle")
    line(scale(1),195,scale(1),451,GREEN,2,"5 4")
    for j,m in enumerate((20,25,40,50,100)):
        row = score[f"p{m}"]
        gain,low,high = (-float(row[k]) for k in ("gain_pct","high_pct","low_pct"))
        h = 218+j*53
        col = GREEN if high<1 else AMBER
        label(565,h+5,f"{m} шаг.",16,INK)
        line(scale(low),h,scale(high),h,col,3)
        for r in (low,high):
            line(scale(r),h-6,scale(r),h+6,col,1.8)
        svg.append(f'<circle cx="{scale(gain):.2f}" cy="{h}" r="5" fill="{col}"/>')
        label(1000,h+5,"+"+fmt(gain)+"%",16,col,True,"end")
    label(565,507,"Пунктир — 1%. Отрезки — 95%-е интервалы.",15,GRAY)
    line(35,540,1005,540)
    label(35,578,"После долгого покоя W включал ускорение позже.",22,INK,True)
    label(35,610,"При первой смене медиана времени до веса быстрой памяти выше 75% выросла с 3 до 4 шагов.",16,GRAY)
    label(35,636,"При повторных сменах каждые 20 шагов медиана у обеих моделей составила один шаг.",16,GRAY)
    svg.extend(["</g>","</svg>"])
    destination.write_text("\n".join(svg)+"\n",encoding="utf-8")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--folder",type=Path,default=ROOT)
    args = p.parse_args()
    draw(args.folder,args.out)
