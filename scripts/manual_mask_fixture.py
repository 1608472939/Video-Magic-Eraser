from pathlib import Path
import cv2
import numpy as np
src=Path('artifacts/temporal/binary-proxy/frames')
out=Path('artifacts/manual-mask')
for part in ('frames','masks'):
    (out/part).mkdir(parents=True,exist_ok=True)
boxes=[(46,41,107,144),(59,39,106,142),(61,36,101,144),(63,37,105,144),(62,38,120,144),(62,39,120,143),(63,36,116,144),(74,35,113,143),(79,32,118,142),(81,31,124,142),(82,32,134,142),(75,32,136,141)]
writer=cv2.VideoWriter(str(out/'opencv.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),12,(180,320))
assert writer.isOpened()
try:
    for i,(x0,y0,x1,y1) in enumerate(boxes):
        name=f'{i:05}.png'
        frame=cv2.imread(str(src/name))
        mask=np.zeros(frame.shape[:2],np.uint8)
        mask[y0:y1,x0:x1]=255
        assert cv2.imwrite(str(out/'frames'/name),frame)
        assert cv2.imwrite(str(out/'masks'/name),mask)
        writer.write(cv2.inpaint(frame,mask,3,cv2.INPAINT_TELEA))
finally:
    writer.release()
