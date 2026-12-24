"""Flatten the planned outfits into looks/*.jpg for the README."""
import cv2,numpy as np,os
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+'/';W,H=550,995;os.makedirs(R+'looks',exist_ok=True)
A,B,C='minus_9_jacket','simple_jacket','simple_jacket2'
L={'day1-and-8':('half_shirt','blue_jeans',B),'day2':('simple_full_shirt','blue_jeans',B),'day3':('wollen_shirt2','wollen_pant',A),'day4':('turtle_neck','simple_black_pant_formal',B),'day5':('wollen_shirt1','cream_formal_spant',C),'day6':('turtle_neck2','deep_green_track_suit',C),'day7':('turtle_neck','wollen_pant',A)}
clip=np.zeros((560,W),np.uint8);cv2.fillPoly(clip,[(np.array([(.404,0),(.596,0),(.596,.17),(.635,.21),(.635,1),(.365,1),(.365,.21),(.404,.17)])*[W,560]).astype(int)],255)
for n,(s,p,j) in L.items():
    b=np.full((H,W,3),(223,231,236),np.float32)
    for f,y,c in((p,int(H*.428),0),(j+'_back',0,0),(s+'_torso',0,1),(j+'_open',0,0)):
        i=cv2.resize(cv2.imread(f'{R}closet/img/{f}.webp',-1),(W,560),interpolation=cv2.INTER_AREA).astype(np.float32);a=i[...,3:]/255
        if c:a=a*(clip[...,None]/255)
        h=min(560,H-y);b[y:y+h]=b[y:y+h]*(1-a[:h])+i[:h,:,:3]*a[:h]
    cv2.imwrite(f'{R}looks/{n}.jpg',b.astype(np.uint8),[cv2.IMWRITE_JPEG_QUALITY,88])
