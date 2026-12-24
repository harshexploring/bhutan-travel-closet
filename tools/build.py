"""Turn flat photos into clean hanging garments (closet/img/*.webp).
Run from anywhere:  python tools/build.py [garment names]
T = tops and jackets, B = pants. Points are pixels in the upright photo scaled to
2000 px on its long side; read them off the images made by tools/grid.py.
ROT = cv2.rotate code that turns the photo upright (0 cw, 1 180, 2 ccw, None as is).
PROT = boxes (x0,y0,x1,y1) kept from the background clean-up: labels, buttons, cords.
Needs: opencv-python-headless numpy scipy"""
import cv2,numpy as np,sys,json
from scipy.interpolate import RBFInterpolator,PchipInterpolator
from scipy.ndimage import distance_transform_edt
from concurrent.futures import ProcessPoolExecutor
import os
P=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'')
os.chdir(os.path.dirname(os.path.abspath(__file__)));os.makedirs('out',exist_ok=True)
ROT={'half_shirt':0,'simple_full_shirt':2,'turtle_neck':1,'turtle_neck2':1,'wollen_shirt1':1,'wollen_shirt2':0,'blue_jeans':1,'cream_formal_spant':1,'deep_green_track_suit':None,'simple_black_pant_formal':None,'wollen_pant':1,'minus_9_jacket':1,'simple_jacket':2,'simple_jacket2':1}
K=1.4; W,H=1100,1120; C=550
T={}
def top(n,sh,arm,mid,hem,collar,neck,SL,SR,rib=None,extra=[],split=None,kind='shirts',neckbase=None,collar_mid=None):
    T[n]=dict(sh=sh,arm=arm,mid=mid,hem=hem,collar=collar,neck=neck,SL=SL,SR=SR,rib=rib,extra=extra,split=split,kind=kind,neckbase=neckbase,collar_mid=collar_mid)
top('half_shirt',[(623,116),(1167,98)],[(580,391),(1228,338)],[(580,611),(1265,611)],[(592,872),(950,895),(1312,912)],[(782,55),(995,30)],(898,156),
 ([(623,116),(480,195),(345,283)],[(580,391),(510,405),(440,418)]),([(1167,98),(1313,153),(1413,220)],[(1228,338),(1300,338),(1362,334)]))
top('simple_full_shirt',[(660,127),(1179,90)],[(629,402),(1203,365)],[(623,603),(1246,603)],[(615,915),(930,915),(1243,915)],[(800,68),(1014,42)],(922,158),
 ([(660,127),(501,200),(299,335),(134,469),(98,616)],[(611,381),(489,402),(464,451),(318,530),(171,616),(122,699)]),
 ([(1191,90),(1399,255),(1588,378),(1735,469),(1778,542)],[(1222,365),(1277,371),(1466,481),(1643,573),(1759,612)]),rib=[(616,882),(930,819),(1244,842)])
top('turtle_neck',[(641,193),(1173,169)],[(599,419),(1197,413)],[(605,657),(1216,657)],[(601,916),(920,916),(1236,916)],[(838,25),(982,20)],(904,183),
 ([(641,193),(501,260),(305,352),(122,462),(76,547)],[(574,419),(452,443),(293,517),(147,590),(79,600)]),
 ([(1173,169),(1344,224),(1588,272),(1833,321),(1906,352)],[(1222,407),(1466,411),(1710,419),(1820,419),(1896,428)]),neckbase=[(788,138),(1026,132)])
top('turtle_neck2',[(757,202),(1240,250)],[(703,428),(1307,442)],[(745,611),(1274,611)],[(800,919),(1060,919),(1322,919)],[(938,43),(1048,46)],(996,214),
 ([(757,202),(611,275),(367,373),(147,470),(70,544)],[(684,418),(525,422),(342,495),(183,556),(65,599)]),
 ([(1240,250),(1466,330),(1710,391),(1994,462)],[(1326,440),(1527,470),(1771,519),(1985,547)]),neckbase=[(898,140),(1093,183)],extra=[((742,782),(1328,782))])
top('wollen_shirt1',[(709,127),(1219,109)],[(690,359),(1249,353)],[(678,603),(1264,603)],[(727,919),(953,888),(1225,919)],[(867,76),(1073,76)],(971,182),
 ([(709,127),(501,255),(305,378),(159,494),(112,542)],[(666,357),(489,432),(305,518),(195,569),(122,591)]),
 ([(1219,109),(1368,188),(1588,310),(1771,432),(1811,475)],[(1271,347),(1344,384),(1527,463),(1710,542),(1778,552)]),rib=[(682,830),(953,826),(1252,848)])
top('wollen_shirt2',[(648,132),(1191,101)],[(623,376),(1228,358)],[(601,621),(1271,621)],[(660,898),(977,902),(1277,896)],[(819,46),(1026,40)],(935,172),
 ([(648,132),(507,260),(305,492),(189,670),(149,737)],[(611,370),(568,358),(501,437),(379,651),(287,731),(214,794)]),
 ([(1191,101),(1393,224),(1588,346),(1784,480),(1857,560)],[(1258,370),(1466,480),(1637,578),(1735,623),(1808,645)]),rib=[(605,798),(953,847),(1283,834)])
top('minus_9_jacket',[(690,263),(1179,254)],[(652,500),(1250,495)],[(617,794),(1283,757)],[(615,919),(953,919),(1301,919)],[(782,147),(1106,122)],(938,232),
 ([(690,263),(501,403),(305,525),(79,709),(53,743)],[(605,590),(513,617),(305,733),(153,812),(110,827)]),
 ([(1179,254),(1332,320),(1466,397),(1588,434),(1759,513),(1836,599)],[(1264,495),(1466,574),(1649,647),(1771,684),(1811,666)]),neckbase=[(819,226),(1087,226)],
 split=[(912,0),(912,1000)],kind='jackets',extra=[((694,409),(1179,393)),((667,607),(1225,586),1),((660,873),(1246,855),1)],collar_mid=(941,3))
top('simple_jacket',[(709,115),(1234,115)],[(648,384),(1295,390)],[(641,640),(1319,628)],[(617,897),(1002,912),(1362,845)],[(861,35),(1063,29)],(980,185),
 ([(709,115),(489,249),(305,396),(159,628),(137,701)],[(635,384),(489,426),(428,506),(305,695),(244,765)]),
 ([(1234,115),(1466,213),(1710,304),(1833,323),(1955,365)],[(1307,390),(1527,420),(1710,457),(1833,487),(1940,487)]),neckbase=[(815,82),(1110,74)],split=[(975,170),(987,225),(999,542),(1002,909)],kind='jackets')
top('simple_jacket2',[(678,156),(1246,114)],[(635,431),(1301,389)],[(648,694),(1319,670)],[(690,895),(984,916),(1334,916)],[(867,59),(1063,59)],(969,190),
 ([(678,156),(501,260),(305,389),(110,511),(4,608)],[(629,435),(489,523),(305,602),(122,670),(24,688)]),
 ([(1246,114),(1405,181),(1588,217),(1771,254),(1908,291)],[(1326,374),(1405,401),(1588,413),(1771,413),(1896,403)]),neckbase=[(843,132),(1093,126)],
 split=[(969,122),(965,230),(974,535),(990,902)],kind='jackets')
# pants: waist pts(src list), hip pair, crotch, outerL(2), hemL(outer,inner), innerL(2), innerR(2), hemR(inner,outer), outerR(2)
B={
'cream_formal_spant':dict(w=[(141,430),(280,443),(355,434),(390,412),(640,374),(815,315)],hip=[(139,611),(850,611)],c=(460,1012),oL=[(182,1100),(190,1466)],hL=[(190,1798),(436,1828)],iL=[(441,1344),(443,1588)],iR=[(536,1344),(555,1588)],hR=[(575,1815),(736,1820)],oR=[(828,1100),(774,1442)],cy=.40),
'deep_green_track_suit':dict(w=[(114,243),(260,268),(401,295),(560,304),(704,301)],hip=[(46,550),(786,611)],c=(450,1124),oL=[(65,1100),(95,1588)],hL=[(126,1900),(398,1865)],iL=[(428,1405),(407,1649)],iR=[(492,1320),(517,1588)],hR=[(535,1848),(786,1838)],oR=[(775,1100),(767,1588)],cy=.45),
'simple_black_pant_formal':dict(w=[(103,230),(260,240),(430,234),(610,217),(790,207)],hip=[(68,600),(820,500)],c=(400,795),oL=[(50,1000),(58,1400)],hL=[(78,1828),(336,1836)],iL=[(350,1100),(338,1500)],iR=[(470,1100),(490,1500)],hR=[(484,1860),(750,1880)],oR=[(768,1100),(752,1450)],cy=.36),
'wollen_pant':dict(w=[(206,217),(340,245),(496,258),(640,268),(772,262)],hip=[(106,560),(846,560)],c=(476,1022),oL=[(86,1100),(91,1500)],hL=[(90,1890),(396,1846)],iL=[(446,1130),(404,1500)],iR=[(531,1250),(554,1500)],hR=[(580,1850),(880,1836)],oR=[(861,1000),(876,1500)],cy=.44)}
def spl(pts,n=200):
    p=np.array(pts,float);d=np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))];d/=d[-1];t=np.linspace(0,1,n)
    return np.c_[PchipInterpolator(d,p[:,0])(t),PchipInterpolator(d,p[:,1])(t)]
def poly(pts,w,h,s):
    m=np.zeros((h,w),np.uint8);cv2.fillPoly(m,[np.round(np.array(pts)*s*16).astype(np.int32)],255,cv2.LINE_AA,4);return m
def load(n,kind):
    im=cv2.imread(f'{P}{kind}/{n}.jpeg');r=ROT[n]
    return im if r is None else cv2.rotate(im,r)
def refine(im,pl,n=''):
    h,w=im.shape[:2];s=.5;sm=cv2.resize(im,(w//4,h//4),interpolation=3)
    m=np.zeros(sm.shape[:2],np.uint8)
    for q in pl: m|=(poly(q,w//4,h//4,.5)>127).astype(np.uint8)
    e=cv2.getStructuringElement(2,(17,17));d=cv2.getStructuringElement(2,(19,19))
    g=np.full(m.shape,cv2.GC_BGD,np.uint8);g[cv2.dilate(m,d)>0]=cv2.GC_PR_BGD;g[m>0]=cv2.GC_PR_FGD;g[cv2.erode(m,e)>0]=cv2.GC_FGD
    try: cv2.grabCut(sm,g,None,np.zeros((1,65)),np.zeros((1,65)),4,cv2.GC_INIT_WITH_MASK)
    except cv2.error: pass
    o=((g==1)|(g==3)).astype(np.uint8)
    nc,lb,st,_=cv2.connectedComponentsWithStats(o);
    if nc>1:o=(lb==1+st[1:,4].argmax()).astype(np.uint8)
    o=cv2.morphologyEx(o,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8));o=(cv2.GaussianBlur(o.astype(np.float32),(0,0),3)>.5).astype(np.uint8)
    lab=cv2.cvtColor(cv2.GaussianBlur(sm,(0,0),1.2),cv2.COLOR_BGR2LAB).astype(np.float32)*np.float32([.45,1.6,1.6])
    dt=cv2.distanceTransform(o,cv2.DIST_L2,5);core=lab[dt>26]
    core=core[np.random.default_rng(1).choice(len(core),min(len(core),9000),replace=False)]
    _,lb,ce=cv2.kmeans(core,6,None,(3,25,1.),2,cv2.KMEANS_PP_CENTERS)
    ce=ce[np.bincount(lb.ravel(),minlength=6)>len(core)*.03]
    dist=np.min(np.linalg.norm(lab[:,:,None]-ce[None,None],axis=3),axis=2)
    bad=((dist>THR.get(n,17))&(dt<26)).astype(np.uint8);bad=cv2.morphologyEx(bad,cv2.MORPH_OPEN,np.ones((3,3),np.uint8));bad=cv2.dilate(bad,np.ones((7,7),np.uint8))
    for x0,y0,x1,y1 in PROT.get(n,[]):bad[y0//2:y1//2,x0//2:x1//2]=0
    o[(bad>0)&(dt<30)]=0
    o=cv2.morphologyEx(o,cv2.MORPH_OPEN,cv2.getStructuringElement(2,(9,9)))
    nc,lb,st,_=cv2.connectedComponentsWithStats(o)
    if nc>1:o=(lb==1+st[1:,4].argmax()).astype(np.uint8)
    return cv2.resize(o*255,(w,h),interpolation=cv2.INTER_LINEAR)
PROT={'half_shirt':[(800,42,985,115)],'simple_full_shirt':[(808,46,1012,130)],'wollen_shirt2':[(822,42,1024,140)],'wollen_shirt1':[(885,92,1055,170)],
'simple_jacket':[(845,28,1080,130)],'simple_jacket2':[(868,58,1068,170)],'wollen_pant':[(440,236,650,700),(700,630,812,720)],'blue_jeans':[(596,280,645,350),(485,345,530,395),(300,465,335,505)],
'cream_formal_spant':[(325,425,440,475),(620,376,665,455),(270,440,292,520)],'minus_9_jacket':[(1735,480,1838,660),(60,690,150,820)],'simple_black_pant_formal':[(400,250,460,340)]}
THR={'turtle_neck2':15,'cream_formal_spant':13}
def fill(im,m):
    # bleed garment pixels outwards so no bedsheet leaks at edges
    er=cv2.erode((m>127).astype(np.uint8),np.ones((13,13),np.uint8))
    s=.25;e2=cv2.resize(er,None,fx=s,fy=s,interpolation=0);sm=cv2.resize(im,(e2.shape[1],e2.shape[0]),interpolation=3)
    ix=distance_transform_edt(e2==0,return_distances=False,return_indices=True)
    f=cv2.GaussianBlur(sm[ix[0],ix[1]],(0,0),3);f=cv2.resize(f,(im.shape[1],im.shape[0]))
    a=cv2.GaussianBlur(er.astype(np.float32),(0,0),2.5)[...,None]
    return (im*a+f*(1-a)).astype(np.uint8)
def flat(im,m,k):
    if k==0:return im
    lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB).astype(np.float32);s=.1
    L=cv2.resize(lab[...,0],None,fx=s,fy=s,interpolation=3);a=(cv2.resize(m,(L.shape[1],L.shape[0]))>127).astype(np.float32)
    b=cv2.GaussianBlur(L*a,(0,0),16)/(cv2.GaussianBlur(a,(0,0),16)+1e-3);med=np.median(L[a>0])
    b=np.clip(b,med*.5,med*1.6);g=cv2.resize((med/b)**k,(im.shape[1],im.shape[0]))
    lab[...,0]=np.clip(lab[...,0]*g,0,255);return cv2.cvtColor(lab.astype(np.uint8),cv2.COLOR_LAB2BGR)
def tps(dst,src,w,h):
    r=RBFInterpolator(np.array(dst,float),np.array(src,float),kernel='thin_plate_spline',smoothing=0)
    st=8;gx=np.arange(0,w+st,st);gy=np.arange(0,h+st,st);X,Y=np.meshgrid(gx,gy)
    v=r(np.c_[X.ravel(),Y.ravel()]).reshape(*X.shape,2).astype(np.float32)
    N=lambda c:cv2.warpAffine(c,np.float32([[st*K,0,0],[0,st*K,0]]),(int(w*K),int(h*K)),flags=1,borderMode=1)
    return N(v[...,0]),N(v[...,1])
def strip(so,si,do,di,w,h):
    n=160;a,b,c,d=spl(so,n),spl(si,n),spl(do,n),spl(di,n)
    nu=24;u=np.linspace(-.06,1.06,nu)[:,None,None]
    S=(a+(b-a)*u).reshape(-1,2);D=(c+(d-c)*u).reshape(-1,2)
    from scipy.interpolate import LinearNDInterpolator as L
    x0,y0=np.maximum(D.min(0)-4,0);x1,y1=D.max(0)+4;st=2
    X,Y=np.meshgrid(np.arange(x0,x1,st),np.arange(y0,y1,st));v=L(D,S)(X,Y).astype(np.float32);v[np.isnan(v)]=-1
    M=np.float32([[st*K,0,x0*K],[0,st*K,y0*K]]);sz=(int(w*K),int(h*K))
    return [cv2.warpAffine(v[...,i],M,sz,flags=1,borderValue=-1) for i in(0,1)]+[np.r_[c,d[::-1]]]
def samp(im,mx,my): return cv2.remap(im,mx*2,my*2,cv2.INTER_AREA if 0 else cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
def shade(img,m,strength=.42,sig=20):
    a=m.astype(np.float32)/255;b=cv2.GaussianBlur(a,(0,0),sig*K);b=np.clip((b-.5)*2,0,1)
    s=1-strength*(1-b)**1.6
    return np.clip(img*s[...,None],0,255)
def over(base,img,m):
    a=(m.astype(np.float32)/255)[...,None];base[...,:3]=base[...,:3]*(1-a)+img*a;base[...,3:]=base[...,3:]*(1-a)+255*a
def soft(m,s=.8): return cv2.GaussianBlur(m,(0,0),s)
def save(n,b,q=84):
    b=np.clip(b,0,255).astype(np.uint8);b[b[...,3]<3]=0
    cv2.imwrite(f'out/{n}.png',b);w=cv2.resize(b,(1200,int(1200*b.shape[0]/b.shape[1])),interpolation=cv2.INTER_AREA);os.makedirs(P+'closet/img',exist_ok=True);cv2.imwrite(P+f'closet/img/{n}.webp',w,[cv2.IMWRITE_WEBP_QUALITY,82])
def lift(n,im):
    if n not in('cream_formal_spant','half_shirt'):return im
    lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB).astype(np.float32);h,w=im.shape[:2];c=lab[h//3:h//2,w//3:w*2//3,0];md=np.median(c);Lb=cv2.GaussianBlur(lab[...,0],(0,0),9)
    k=np.clip((md-Lb)/md,0,1)
    yw=np.ones(h) if n[0]=='c' else np.clip((np.arange(h)/2-690)/70,0,1)
    lab[...,0]=np.clip(lab[...,0]+(md-Lb).clip(0)*.62*yw[:,None],0,255);return cv2.cvtColor(lab.astype(np.uint8),cv2.COLOR_LAB2BGR)
def tone(n,im):
    im=lift(n,im)
    if n in('simple_black_pant_formal','wollen_pant','deep_green_track_suit','simple_jacket'):
        x=im.astype(np.float32)/255;return (np.clip(x**.88*1.02,0,1)*255).astype(np.uint8)
    return im
def dotop(n):
    t=T[n];jk=t['kind']=='jackets';short=n=='half_shirt';im=load(n,t['kind']);w,h=int(W*K),int(H*K)
    (sl,sr)=t['sh'];hw=268 if jk else 250
    shy=215;hemy=965 if jk else 935;army=425 if jk else 405
    sx=(2*hw)/(sr[0]-sl[0]);s_sy=(sl[1]+sr[1])/2;sc=sx*1.0
    scv=(hemy-shy)/(np.mean([p[1] for p in t['hem']])-s_sy)
    src=[sl,sr,*t['arm'],*t['mid'],*t['hem'],t['neck']];aw=hw+(14 if jk else 8);hwb=hw+(8 if jk else 0)
    midy=(army+hemy)/2-20
    ya=shy+((t['arm'][0][1]+t['arm'][1][1])/2-s_sy)*scv;ym=shy+((t['mid'][0][1]+t['mid'][1][1])/2-s_sy)*scv
    dst=[(C-hw,shy),(C+hw,shy),(C-aw,ya),(C+aw,ya),(C-aw+2,ym),(C+aw-2,ym),(C-hwb,hemy),(C,hemy+6),(C+hwb,hemy),(C,shy+(t['neck'][1]-s_sy)*sc)]
    pr=[t['collar']]+([t['neckbase']] if t['neckbase'] else [])
    cp=[]
    for a,b in pr:
        hx=(b[0]-a[0])/2*sc;y=shy+((a[1]+b[1])/2-s_sy)*sc;y=min(y,shy-34) if (a,b)==tuple(t['neckbase'] or ()) else y;src+=[a,b];dst+=[(C-hx,y),(C+hx,y)];cp.append((hx,y))
    if t['collar_mid']:src.append(t['collar_mid']);dst.append((C,shy+(t['collar_mid'][1]-s_sy)*sc))
    for a,b,*fl in t['extra']:
        y=shy+((a[1]+b[1])/2-s_sy)*scv;ww=(b[0]-a[0])/2*sc*.93 if fl else aw-3 if y>army-60 else hw-2;src+=[a,b];dst+=[(C-ww,y),(C+ww,y)]
    if t['rib']:
        for p,x in zip(t['rib'],(C-hwb-2,C,C+hwb+2)):src.append(p);dst.append((x,hemy-62))
    if t['split']:
        for p in t['split']:
            if s_sy+60<p[1]<850: src.append(p);dst.append((C-(26 if n=='minus_9_jacket' else 0),shy+(p[1]-s_sy)*scv))
    if n=='minus_9_jacket':
        i=src.index((941,3));dst[i]=(C,14)
        j=src.index((782,147));dst[j]=(dst[j][0],118);dst[j+1]=(dst[j+1][0],118)
    lift=min(0,min(y for _,y in cp)-30, (shy+(t['collar_mid'][1]-s_sy)*sc-8) if t['collar_mid'] else 0)
    # source outline for matte
    c0,c1=t['collar'];nb=t['neckbase'] or t['collar'];cm=[t['collar_mid']] if t['collar_mid'] else []
    if n=='minus_9_jacket':cm=[(830,40),(941,0),(1070,40)]
    tor=[sl,nb[0],c0,*cm,c1,nb[1],sr,t['arm'][1],t['mid'][1],*[p[1] for p in t['extra']],t['hem'][2],t['hem'][1],t['hem'][0],*[p[0] for p in t['extra']],t['mid'][0],t['arm'][0]]
    if n=='minus_9_jacket' : tor=[sl,nb[0],c0,*cm,c1,nb[1],sr,t['arm'][1],t['mid'][1],*t['hem'][::-1],t['mid'][0],t['arm'][0]]
    if n=='turtle_neck2': tor=[sl,nb[0],c0,c1,nb[1],sr,t['arm'][1],t['mid'][1],(1328,782),*t['hem'][::-1],(742,782),t['mid'][0],t['arm'][0]]
    pls=[tor]+[list(o)+list(i)[::-1] for o,i in(t['SL'],t['SR'])]
    m=refine(im,pls,n);im=tone(n,flat(fill(im,m),m,0 if jk else (1. if short else .75)))
    mx,my=tps(dst,src,W,H);ti=samp(im,mx,my).astype(np.float32);wm=cv2.remap(m,mx*2,my*2,1)
    # torso destination shape
    nhx,ny=cp[-1];e=26 if jk else 24
    side=spl([(C-hw,shy),(C-hw-(4 if not jk else 6),shy+90),(C-aw,army),(C-aw+2,midy),(C-hwb,hemy-20)],60)
    cor=spl([(C-hwb,hemy-20),(C-hwb+5,hemy-3),(C-hwb+22,hemy+2)],10);L=[(C-nhx+4,ny+6)]+[tuple(p) for p in spl([(C-nhx+4,ny+6),(C-(nhx+hw)/2,(ny+shy)/2-3),(C-hw+16,shy-9),(C-hw,shy)],30)]+[tuple(p) for p in side]+[tuple(p) for p in cor]+[(C,hemy+7)]
    R=[(2*C-x,y) for x,y in L][::-1];body=poly(L+R,w,h,K)
    nk=np.zeros_like(body);x0=int((C-max(c[0] for c in cp)-16)*K);x1=2*int(C*K)-x0;yb=int((shy+(t['neck'][1]-s_sy)*sc+4)*K);nk[:yb,x0:x1]=wm[:yb,x0:x1]
    # inside neck use photo matte rather than flat body polygon
    if n=='minus_9_jacket':
        q=np.zeros_like(nk);cv2.ellipse(q,(int(C*K),int(150*K)),(int(182*K),int(138*K)),0,0,360,255,-1);q[int(150*K):]=255;nk=np.minimum(nk,q)
    nk=cv2.erode((nk>127).astype(np.uint8)*255,np.ones((5,5),np.uint8));nk=soft(nk,1.8);nk=np.clip((nk.astype(np.float32)-100)*4,0,255).astype(np.uint8)
    tb=body.copy();xa,xb=int((C-nhx+4)*K),int((C+nhx-4)*K)
    tb[:int((ny+8)*K),xa:xb]=0
    tm=soft(np.maximum(tb,nk));tm[:3]=0
    # sleeves
    if short: do=[(C-hw,shy),(C-hw-62,shy+68),(C-hw-118,shy+215)];di=[(C-aw+4,army),(C-aw-8,army+30),(C-aw-14,army+62)]
    else:
        q=12 if jk else 0;cy=(925 if jk else 905)
        do=[(C-hw,shy),(C-hw-70-q,shy+80),(C-hw-132-q,shy+300),(C-hw-176-q,cy-22)];di=[(C-aw+4,army),(C-aw-14,army+190),(C-aw-66,cy)]
    full=np.zeros((h,w,4),np.float32);sleeves=np.zeros_like(full)
    for i,(o,inn) in enumerate((t['SL'],t['SR'])):
        f=(lambda p:[(2*C-x,y) for x,y in p]) if i else (lambda p:p)
        a,b,pl=strip(o,inn,f(do),f(di),W,H);sm=soft(poly(pl,w,h,K));si=samp(im,a,b).astype(np.float32);si[(a<0)]=si[a>=0].mean(0)
        over(sleeves,shade(si,sm,.5,16),sm)
    sh_=cv2.GaussianBlur(tm,(0,0),9*K).astype(np.float32)/255
    ss=sleeves.copy();ss[...,:3]*=(1-.38*sh_)[...,None]
    tt=shade(ti,tm,(.26 if n.startswith('turtle') else .36),20);full[:]=ss;over(full,tt,tm);save(n,full)
    tor_=np.zeros_like(full);over(tor_,tt,tm);
    if not jk: save(n+'_torso',tor_)
    else:
        # open version
        sp=np.array(t['split'],float);lx=np.interp(my,sp[:,1],sp[:,0]);left=(mx<lx)
        yy=np.arange(h)/K;nyy=shy+(t['neck'][1]-s_sy)*sc
        ctr=np.array([ (np.where(left[r])[0].max() if left[r].any() else C*K) for r in range(h)],float);ctr=cv2.GaussianBlur(ctr[:,None].astype(np.float32),(1,0),9,borderType=cv2.BORDER_REPLICATE).ravel() if 0 else np.convolve(np.pad(ctr,20,mode='edge'),np.ones(41)/41,'valid')
        top0=ny-10;g=np.interp(yy,[top0,nyy,hemy],[58,66,128]) if n!='minus_9_jacket' else np.interp(yy,[ny,hemy],[84,122])
        XX=np.arange(w)[None].repeat(h,0).astype(np.float32);YY=np.arange(h)[:,None].repeat(w,1).astype(np.float32)
        fr=np.zeros_like(full);tpm=np.zeros((h,w,4),np.float32);over(tpm,ti,tm);tpm[...,3]=tm
        for side_ in(0,1):
            edge=(C-aw)*K if side_==0 else (C+aw)*K
            newc=(C*K-g*K) if side_==0 else (C*K+g*K)
            k=(ctr-edge)/(newc-edge);mpx=(edge+(XX-edge)*k[:,None]).astype(np.float32)
            pi=cv2.remap(tpm,mpx,YY,1);inside=(XX<newc[:,None]) if side_==0 else (XX>newc[:,None])
            pm=np.where(inside,pi[...,3],0).astype(np.uint8)
            cut=(ny-4 if n=='minus_9_jacket' else 0)
            pm[:max(0,int(cut*K))]=0;pm=soft(pm);over(fr,shade(pi[...,:3],pm,.45,13),pm)
        front=ss.copy();over(front,fr[...,:3],fr[...,3].astype(np.uint8));save(n+'_open',front)
        bk=np.zeros_like(full);bm=tm.copy();bm[int((nyy+20)*K):]=0;over(bk,ti*(.95 if n=='minus_9_jacket' else .72),bm);save(n+'_back',bk)
    v=im[(m>127)];med=np.median(v,axis=0)[::-1].astype(int).tolist();return n,med
def dobot(n):
    im=load(n,'pants');w,h=int(W*K),int(H*K);wy,hemy=24,1090;L=hemy-wy
    if n=='blue_jeans':
        cy=wy+.40*L
        src=[(290,302),(480,302),(632,298),(279,428),(634,425),(284,611),(668,640),(680,800),(354,1197),(694,1100),(388,1466),(678,1466),(421,1710),(676,1710),(432,1888),(676,1888)]
        dst=[(342,wy),(450,wy+4),(C,wy+8),(322,wy+85),(C,wy+85),(303,wy+205),(C,wy+240),(C+2,cy),(313,wy+590),(C-14,wy+560),(326,wy+770),(C-22,wy+770),(336,wy+950),(C-28,wy+950),(340,hemy),(C-30,hemy)]
        sp=[(290,300),(480,304),(674,290),(655,415),(690,640),(699,800),(694,1100),(678,1466),(678,1890),(430,1890),(421,1710),(388,1466),(354,1197),(284,611),(279,428)]
    else:
        b=B[n];cy=wy+b['cy']*L;x=np.linspace(-1,1,len(b['w'])) if n!='cream_formal_spant' else np.array([-1,-.6,-.3,-.24,.42,1])
        ww=214;hp=252;ho=212;hi=34 if n!='simple_black_pant_formal' else 32
        sm=lambda k:wy+k*L
        src=b['w']+b['hip']+[b['c']]+b['oL']+b['hL']+b['iL']+b['iR']+b['hR']+b['oR']
        dst=[(C+ww*q,wy+8*(1-q*q)) for q in x]+[(C-hp,sm(.21)),(C+hp,sm(.21)),(C,cy),(C-hp+8,sm(.52)),(C-hp+24,sm(.77)),(C-ho,hemy),(C-hi,hemy+4),(C-16,sm(.70)),(C-26,sm(.85)),(C+16,sm(.70)),(C+26,sm(.85)),(C+hi,hemy+4),(C+ho,hemy),(C+hp-8,sm(.52)),(C+hp-24,sm(.77))]
        sp=b['w']+[b['hip'][1]]+b['oR']+b['hR'][::-1]+b['iR'][::-1]+[b['c']]+b['iL']+b['hL'][::-1]+b['oL'][::-1]+[b['hip'][0]]
    m=refine(im,[sp],n);im=tone(n,flat(fill(im,m),m,.25 if n=='blue_jeans' else .7));mx,my=tps(dst,src,W,H)
    if n=='blue_jeans':
        cx=int(C*K);mx[:,cx:cx*2]=mx[:,:cx][:,::-1];my[:,cx:cx*2]=my[:,:cx][:,::-1]
        wl=[(342,wy),(322,wy+85),(303,wy+205),(306,wy+400),(315,wy+590),(327,wy+770),(336,wy+950),(341,hemy)];inn=[(C-30,hemy+3),(C-28,wy+950),(C-22,wy+770),(C-14,wy+580),(C-1,cy+4)]
        LL=[(C,wy+8),(450,wy+5)]+[tuple(p) for p in spl(wl)]+[tuple(p) for p in spl(inn)]
    else:
        sm=lambda k:wy+k*L
        LL=[(C,wy+8),(C-ww/2,wy+6)]+[tuple(p) for p in spl([(C-ww,wy),(C-ww-14,wy+70),(C-hp,sm(.21)),(C-hp+3,sm(.36)),(C-hp+8,sm(.52)),(C-hp+24,sm(.77)),(C-ho,hemy)])]+[tuple(p) for p in spl([(C-hi,hemy+4),(C-26,sm(.85)),(C-16,sm(.70)),(C-1,cy+4)])]
    pm=soft(poly(LL+[(2*C-x,y) for x,y in LL][::-1],w,h,K));ti=samp(im,mx,my).astype(np.float32)
    if n=='blue_jeans':
        # one leg was photographed folded: mirrored half; draw the centre seam + fly stitching
        ov=np.zeros((h,w),np.float32);cv2.line(ov,(cx,int((wy+70)*K)),(cx,int(cy*K)),1,3,cv2.LINE_AA);ti*=(1-.5*cv2.GaussianBlur(ov,(0,0),1.6)*1.6).clip(.3,1)[...,None]
        st=np.zeros((h,w),np.float32);pts=(spl([(C+42,wy+72),(C+42,wy+210),(C+30,wy+255),(C+3,wy+285)],60)*K).astype(int)
        for a in range(0,58,2):cv2.line(st,tuple(map(int,pts[a])),tuple(map(int,pts[a+1])),1,2,cv2.LINE_AA)
        ti=ti*(1-st[...,None]*.6)+np.float32([150,165,185])*st[...,None]*.6
    full=np.zeros((h,w,4),np.float32);over(full,shade(ti,pm,.48,20),pm);save(n,full)
    return n,np.median(im[m>127],axis=0)[::-1].astype(int).tolist()
def run(n):
    cv2.setNumThreads(2)
    try:return dotop(n) if n in T else dobot(n)
    except Exception as e:
        import traceback;return n,traceback.format_exc()[-600:]
if __name__=='__main__':
    ns=sys.argv[1:] or list(ROT)
    with ProcessPoolExecutor(5) as e: r=dict(e.map(run,ns))
    for k,v in r.items():print(k,v)
    def sheet(ns,o,cols):
        c=[]
        for n in ns:
            i=cv2.imread(f'out/{n}.png',-1)
            if i is None:i=np.zeros((int(H*K),int(W*K),4),np.uint8)
            i=cv2.resize(i,(660,672),interpolation=3).astype(np.float32);a=i[...,3:]/255;c.append((i[...,:3]*a+np.float32([225,230,235])*(1-a)).astype(np.uint8))
        while len(c)%cols:c.append(np.full_like(c[0],255))
        cv2.imwrite(o,np.vstack([np.hstack(c[i:i+cols]) for i in range(0,len(c),cols)]))
    sheet(['half_shirt','simple_full_shirt','turtle_neck','turtle_neck2','wollen_shirt1','wollen_shirt2'],'out/s1.jpg',3)
    sheet(['blue_jeans','cream_formal_spant','deep_green_track_suit','simple_black_pant_formal','wollen_pant'],'out/s2.jpg',3)
    j=['minus_9_jacket','simple_jacket','simple_jacket2'];sheet(j+[x+'_open' for x in j]+[x+'_back' for x in j],'out/s3.jpg',3)
