from pathlib import Path
import cv2 as cv
import numpy as np

import sys
root=Path(sys.argv[1]).resolve()
cap=cv.VideoCapture(str(root/'shop-platform-comparison.mp4'))
frames=[]
while True:
    ok,image=cap.read()
    if not ok: break
    frames.append(image[24:])
cap.release()
assert len(frames)==65
sift=cv.SIFT_create(contrastThreshold=.014)
matcher=cv.BFMatcher()
def features(index, left, right):
    gray=cv.cvtColor(frames[index][:,:320],cv.COLOR_BGR2GRAY)
    allowed=np.full(gray.shape,255,np.uint8)
    allowed[:,left:right]=0
    return sift.detectAndCompute(gray,allowed)

# Manually traced person bounds at five-frame intervals, in the original panel.
keys=np.array([0,5,10,15,20,25,30,35,40,45,50,55,60,64])
boxes=np.array([
    [67,18,158,180],[104,20,173,180],[132,26,193,180],
    [154,30,210,170],[178,35,230,157],[188,44,239,158],
    [197,48,240,145],[207,48,248,140],[207,50,247,133],
    [209,51,246,125],[212,54,248,124],[218,56,252,120],
    [218,57,251,117],[218,56,253,118],
])
def bounds(i):
    return np.array([round(np.interp(i,keys,column)) for column in boxes.T])

def visible(i):
    x0,y0,x1,y1=bounds(i)
    image=np.full((180,320),255,np.uint8)
    image[max(0,y0-6):y1+7,max(0,x0-7):x1+8]=0
    return image

references=(0,5,20,25,30,40,52,64)
writer=cv.VideoWriter(str(root/'shop-background-full-comparison.mp4'),cv.VideoWriter_fourcc(*'mp4v'),12,(960,180))
assert writer.isOpened()
single=cv.VideoWriter(str(root/'shop-background-full.mp4'),cv.VideoWriter_fourcc(*'mp4v'),12,(320,180))
assert single.isOpened()
try:
    for i in range(len(frames)):
        x0,y0,x1,y1=bounds(i)
        kp,d=features(i,max(0,x0-8),x1+8)
        mask=255-visible(i)
        candidate=[]
        for ref in references:
            if abs(ref-i)<10: continue
            rx0,_,rx1,_=bounds(ref)
            points,desc=features(ref,max(0,rx0-8),rx1+8)
            pairs=[m for m,n in matcher.knnMatch(desc,d,k=2) if m.distance<.72*n.distance]
            if len(pairs)<12: continue
            a=np.float32([points[m.queryIdx].pt for m in pairs])
            b=np.float32([kp[m.trainIdx].pt for m in pairs])
            h,inliers=cv.findHomography(a,b,cv.RANSAC,2)
            if h is None or inliers.sum()<12: continue
            allowed=cv.warpPerspective(visible(ref),h,(320,180),flags=cv.INTER_NEAREST)>0
            coverage=allowed[mask>0].mean()
            candidate.append((coverage,int(inliers.sum()),ref,h,allowed))
        coverage,support,ref,h,allowed=max(candidate,key=lambda item:(int(item[0]*100),item[1]))
        warped=cv.warpPerspective(frames[ref][:,:320],h,(320,180))
        print(i,ref,round(coverage,3),support)
        original=frames[i][:,:320]
        source_lab=cv.cvtColor(warped.astype(np.float32)/255,cv.COLOR_BGR2LAB)
        target_lab=cv.cvtColor(original.astype(np.float32)/255,cv.COLOR_BGR2LAB)
        dilated=cv.dilate(mask,cv.getStructuringElement(cv.MORPH_ELLIPSE,(25,25)))
        inner=cv.dilate(mask,cv.getStructuringElement(cv.MORPH_ELLIPSE,(11,11)))
        ring=(dilated>0)&(inner==0)&allowed
        delta=target_lab-source_lab
        offset=np.median(delta[ring],axis=0) if ring.any() else np.zeros(3)
        reliable=ring&(np.linalg.norm(delta-offset,axis=2)<12)
        if reliable.sum()>40:
            offset=np.median(delta[reliable],axis=0)
        corrected=source_lab+np.clip(offset,[-12,-8,-8],[12,8,8])
        warped=np.clip(cv.cvtColor(corrected.astype(np.float32),cv.COLOR_LAB2BGR)*255,0,255)
        distance=cv.distanceTransform((mask==0).astype(np.uint8),cv.DIST_L2,5)
        alpha=np.clip(1-distance/7,0,1)*allowed
        print("Lab offset:",np.round(offset,2))
        result=np.round(np.where(((mask>0)&~allowed)[...,None],frames[i][:,640:],original)*(1-alpha[...,None])+warped*alpha[...,None]).astype(np.uint8)
        joined=np.hstack([original,frames[i][:,640:],result])
        writer.write(joined)
        single.write(result)
        if i==10: cv.imwrite(str(root/'shop-background-full-frame10.png'),joined)
finally:
    writer.release()
    single.release()





