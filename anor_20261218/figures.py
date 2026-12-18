"""Generate the journal's two vector figures from the archived numerical records."""
import os
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from pathlib import Path
from math import log10
from statistics import median
import json

# Set ANOR_FONT and ANOR_BOLD to equivalent local TrueType files on other systems.
pdfmetrics.registerFont(TTFont('Axis',os.getenv('ANOR_FONT','C:/Windows/Fonts/arial.ttf')))
pdfmetrics.registerFont(TTFont('AxisBold',os.getenv('ANOR_BOLD','C:/Windows/Fonts/arialbd.ttf')))
src = Path('.') if Path('reference_checks.json').is_file() else Path('../ANOR_model')
ink,muted,grid,blue,ochre = map(HexColor,['#152e40','#364b5a','#b8c4cb','#00685d','#99451c'])
def label(c,x,y,s,size=9,anchor='center',bold=False,color=ink):
    c.setFillColor(color)
    c.setFont('AxisBold' if bold else 'Axis',size)
    {'left':c.drawString,'center':c.drawCentredString,'right':c.drawRightString}[anchor](x,y,str(s))

def line(c,x,y,u,v,color=grid,width=.55):
    c.setStrokeColor(color)
    c.setLineWidth(width)
    c.line(x,y,u,v)

def mark(c,x,y,color,r=2.55,shape='dot'):
    c.setFillColor(color)
    if shape=='box':
        c.rect(x-r,y-r,2*r,2*r,stroke=0,fill=1)
    elif shape=='triangle':
        v=c.beginPath()
        v.moveTo(x-r-0.4,y-r)
        v.lineTo(x+r+0.4,y-r)
        v.lineTo(x,y+r+0.6)
        v.close()
        c.drawPath(v,fill=1,stroke=0)
    elif shape=='cross':
        for s in [1,-1]:
            line(c,x-r,y-r*s,x+r,y+r*s,color,1.45)
    else:
        c.circle(x,y,r,stroke=0,fill=1)

# The final width is 119 mm. Font sizes are 8.2 to 9.5 pt.
W=119*72/25.4
def canvas(filename,height,title):
    c=Canvas(filename,pagesize=(W,height),initialFontName='Axis',initialFontSize=9,invariant=1)
    c.setCreator('ReportLab')
    c.setTitle(title)
    c.setAuthor('')
    return c

data=[r for r in json.loads((src/'reference_checks.json').read_text()) if r['mode']=='path']
c=canvas('Fig1.pdf',193,'Original model accuracy')
subscript={0:'1',-2:'0.01',-4:'1e-4',-6:'1e-6',-8:'1e-8'}
for i,key in enumerate(['gap','dist']):
    left=24+i*169
    X=lambda j:left+15+35*j
    Y=lambda a:38+16.5*(a+8)
    label(c,left-18,182,'a' if i==0 else 'b',9.5,'left',True)
    label(c,left+68,182,'Residual / step' if i==0 else 'Distance / step',9.1)
    for j in range(-8,1,2):
        line(c,left,Y(j),left+139,Y(j))
        label(c,left-3,Y(j)-2.9,subscript[j],8.2,'right',color=muted)
    for j,scale in enumerate([.5,.05,.005,.0005]):
        label(c,X(j),23.5,str(scale),8.2)
        group=[r for r in data if r['scale']==scale]
        assert len(group)==120
        vals=[((2*r[key])**.5 if key=='gap' else r[key])/r['step'] for r in group]
        for k,v in enumerate(vals):
            assert -8.1<=log10(v)<=0
            mark(c,X(j)+(((k*67)%121)-60)*.149,Y(log10(v)),HexColor('#398682' if i==0 else '#bb7048'),.9)
        y=Y(log10(median(vals)))
        line(c,X(j)-10,y,X(j)+10,y,ink,1.95)
    label(c,left+68,7,'Smoothing parameter times L',8.45)
c.save()

rows=[json.loads(s) for f in ['formal','followup'] for s in (src/f/'raw.jsonl').read_text().splitlines()]
subset=[r for r in rows if r['task'] in ('frozen','fresh','replay') and r['family']=='l1'
        and r['shape']==1000 and r['n']==2048 and r['sigma']==1e-6 and r['rep']==0]
c=canvas('Fig2.pdf',180,'Newton directions by seed')
X=lambda j:36+31*j
Y=lambda a:33+.595*a
for k in range(0,201,50):
    line(c,21,Y(k),332,Y(k))
    label(c,17,Y(k)-3,k,8.5,'right',color=muted)
line(c,175.5,22,175.5,154,muted,.55)
label(c,3,167,'Newton directions',8.75,'left',True)
series=[('Reset',ochre,'triangle'),('Wait',blue,'dot'),('Geom',ink,'box'),('Limit',ochre,'cross')]
for j,(name,color,shape) in enumerate(series):
    mark(c,113+j*57,170,color,2.55,shape)
    label(c,120+j*57,167,name,8.7,'left')
for j,seed in enumerate(list(range(10,15))+list(range(30,35))):
    label(c,X(j),20,seed,8.5)
    for i,(name,color,shape) in enumerate(series[:3]):
        r,=[r for r in subset if r['seed']==seed and r['method']==name]
        x,y=X(j)+(i-1)*7,Y(r['counts']['newton'])
        line(c,x,33,x,y,color,.8)
        mark(c,x,y,color,2.55,shape if r['status']=='pass' else 'cross')
label(c,98,5,'Development seeds',9)
label(c,253,5,'Fresh seeds',9)
c.save()
