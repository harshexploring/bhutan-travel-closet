"""Rotate photos upright and draw a 100 px measuring grid, for picking landmarks.
Usage: python tools/grid.py shirts/new_shirt.jpeg:2   (rotation: 0 cw, 1 180, 2 ccw, - none)
Writes tools/out/<name>_grid.png"""
import cv2,sys,os
O=os.path.join(os.path.dirname(os.path.abspath(__file__)),'out');os.makedirs(O,exist_ok=True)
for a in sys.argv[1:]:
    f,_,r=a.rpartition(':');im=cv2.imread(f)
    if r!='-':im=cv2.rotate(im,int(r))
    s=2000/max(im.shape[:2]);im=cv2.resize(im,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
    for k in range(0,2000,100):
        c=(0,0,255) if k%500==0 else (200,200,0)
        cv2.line(im,(k,0),(k,2000),c,1);cv2.line(im,(0,k),(2000,k),c,1)
        for p in((k+2,16),(2,k+16)):cv2.putText(im,str(k),p,0,.55,(0,0,255),2)
    o=f'{O}/{os.path.splitext(os.path.basename(f))[0]}_grid.png';cv2.imwrite(o,im);print(o,im.shape)
