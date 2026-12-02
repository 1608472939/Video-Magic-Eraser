from pathlib import Path
from zipfile import ZipFile
import cv2 as cv
import numpy as np
import sys
p=Path(sys.argv[1]).resolve()
z=ZipFile(Path(__file__).resolve().parents[2]/'tests/fixtures/left-shadow-integration.zip')
def read(path,mode):
    return cv.imdecode(np.frombuffer(z.read(path),np.uint8),mode)
frames=[read(f'frames/{i:05}.jpg',1) for i in range(112)]
masks=[cv.bitwise_or(read(f'person_masks/{i:05}.png',0),read(f'shadow_masks/{i:05}.png',0)) for i in range(112)]
kernel=cv.getStructuringElement(cv.MORPH_ELLIPSE,(7,7))
masks=[cv.dilate(m,kernel) for m in masks]
sift=cv.SIFT_create(contrastThreshold=.014)
feat=[sift.detectAndCompute(cv.cvtColor(f,cv.COLOR_BGR2GRAY),255-m) for f,m in zip(frames,masks)]
matcher=cv.BFMatcher()
cap=cv.VideoCapture(str(p/'ground-shadow-comparison.mp4'))
out=cv.VideoWriter(str(p/'ground-background-full.mp4'),cv.VideoWriter_fourcc(*'mp4v'),12,(180,320))
compare=cv.VideoWriter(str(p/'ground-background-full-comparison.mp4'),cv.VideoWriter_fourcc(*'mp4v'),12,(540,320))
assert out.isOpened() and compare.isOpened()
coverage=[]
for i,(original,mask) in enumerate(zip(frames,masks)):
    ok,panel=cap.read()
    assert ok and panel.shape[:2]==(344,540)
    baseline=panel[24:,360:]
    result=np.where((mask>0)[...,None],baseline,original)
    if mask.any():
        k,d=feat[i]
        candidates=[]
        for j in sorted(set(range(0,112,5)) | set(range(max(0,i-6),min(112,i+7)))):
            if abs(i-j)<2: continue
            kp,desc=feat[j]
            if d is None or desc is None or len(d)<2: continue
            pairs=[a for a,b in matcher.knnMatch(desc,d,k=2) if a.distance<.72*b.distance]
            if len(pairs)<10: continue
            x=np.float32([kp[a.queryIdx].pt for a in pairs])
            y=np.float32([k[a.trainIdx].pt for a in pairs])
            h,inliers=cv.findHomography(x,y,cv.RANSAC,1.5)
            if h is None or inliers.sum()<10 or inliers.mean()<0.55: continue
            allowed=cv.warpPerspective(255-masks[j],h,(180,320),flags=cv.INTER_NEAREST)>0
            ratio=allowed[mask>0].mean()
            if ratio >= 0.1: candidates.append((ratio,int(inliers.sum()),j,h,allowed))
        if candidates:
            ratio,_,j,h,allowed=max(candidates,key=lambda v:(int(v[0]*100),v[1]))
            coverage.append(ratio)
            warped=cv.warpPerspective(frames[j],h,(180,320))
            src=cv.cvtColor(warped.astype(np.float32)/255,cv.COLOR_BGR2LAB)
            dst=cv.cvtColor(original.astype(np.float32)/255,cv.COLOR_BGR2LAB)
            dist=cv.distanceTransform((mask==0).astype(np.uint8),cv.DIST_L2,5)
            ring=(dist>=6)&(dist<=14)&allowed
            offset=np.median((dst-src)[ring],axis=0) if ring.any() else np.zeros(3)
            corrected=(src+np.clip(offset,[-12,-8,-8],[12,8,8])).astype(np.float32)
            warped=np.clip(cv.cvtColor(corrected,cv.COLOR_LAB2BGR)*255,0,255)
            alpha=(np.clip(1-dist/7,0,1)*allowed)[...,None]
            result=np.round(result*(1-alpha)+warped*alpha).astype(np.uint8)
    out.write(result)
    compare.write(np.hstack((original,baseline,result)))
    if i==24: cv.imwrite(str(p/'ground-background-frame24.png'),np.hstack((original,baseline,result)))
cap.release()
out.release()
compare.release()
print('aligned frames:',len(coverage),'mean mask coverage:',np.mean(coverage))


