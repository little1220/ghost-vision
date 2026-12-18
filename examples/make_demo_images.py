"""Generates the README demo images from synthetic scenes (no third-party footage)."""
import sys
import numpy as np
from PIL import Image, ImageDraw
from ghost_vision import compose_trajectory, compare_cut, GhostConfig
out = sys.argv[1]
W,H=960,540
def scene(sky, ground):
    yy=np.linspace(0,1,H)[:,None,None]
    top=np.array(sky[0],dtype=np.float32); bot=np.array(sky[1],dtype=np.float32)
    arr=np.repeat(top+(bot-top)*yy, W, axis=1)
    im=Image.fromarray(arr.astype(np.uint8)); d=ImageDraw.Draw(im)
    d.rectangle((0,420,W,H),fill=ground)
    for x,h,c in ((90,150,(70,80,110)),(230,90,(90,100,130)),(760,190,(60,70,100)),(860,120,(85,95,125))):
        d.rectangle((x,420-h,x+70,420),fill=c)
        for wy in range(420-h+14,410,26):
            d.rectangle((x+12,wy,x+26,wy+12),fill=(240,220,150)); d.rectangle((x+42,wy,x+56,wy+12),fill=(240,220,150))
    return im
def with_ball(bg,x,y,r=34,c=(245,120,40)):
    im=bg.copy(); d=ImageDraw.Draw(im); d.ellipse((x-r,y-r,x+r,y+r),fill=c); d.ellipse((x-r*0.45,y-r*0.55,x-r*0.05,y-r*0.15),fill=(255,205,150)); return im
day=scene(((120,170,230),(215,230,245)),(95,150,90))
dusk=scene(((60,50,110),(240,150,110)),(70,90,80))
pts=[(110+50*i+8*i*i, 100+8.5*i*i) for i in range(7)]
res=compose_trajectory([with_ball(day,x,y) for x,y in pts], GhostConfig(max_width=960))
res.image.save(f"{out}/demo_trajectory.png"); print(res.mode_used, res.hint)
a=[with_ball(day,300+60*i,300) for i in range(5)]
b=[with_ball(dusk,640-60*i,300) for i in range(5)]
cut=compare_cut(a,b,GhostConfig(max_width=960)); cut.image.save(f"{out}/demo_cut_continuity.png"); print(cut.verdict,cut.hint)
