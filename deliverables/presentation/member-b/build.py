from pathlib import Path
import cv2, csv
import numpy as np
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE
from src.optical_flow.farneback import bidirectional_flow, align_history

base=Path('artifacts/temporal/binary-proxy')
dest=Path('deliverables/presentation/member-b')
dest.mkdir(parents=True,exist_ok=True)
clip=base/'clip-88-111'
def frame(i):
    return cv2.imread(str(base/'frames'/f'{i:05}.png'))
def video_frame(path,i):
    cap=cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES,i)
    ok, img=cap.read()
    cap.release()
    if not ok: raise RuntimeError(path)
    return img
i=95
a,b=(cv2.cvtColor(frame(j),cv2.COLOR_BGR2GRAY) for j in (i-1,i))
f,g=bidirectional_flow(a,b)
m=cv2.imread(str(base/'off'/f'{i-1:05}.png'),0)
aligned,valid,_=align_history(m,a,b,f,g)
mag,ang=cv2.cartToPolar(g[...,0],g[...,1],angleInDegrees=True)
hsv=np.zeros((*b.shape,3),np.uint8)
hsv[...,0]=ang/2
hsv[...,1]=255
hsv[...,2]=np.minimum(mag*25,255)
for name,img in {'flow':cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR),'valid':valid.astype(np.uint8)*255,'aligned':aligned,'original':frame(i),'opencv':video_frame(clip/'opencv-off.mp4',i-88),'propainter':video_frame(clip/'results/off/frames/inpaint_out.mp4',i-88)}.items():
    assert cv2.imwrite(str(dest/f'{name}.png'),img)
rows=list(csv.DictReader((base/'metrics.csv').open()))
case=max((r for r in rows if r['mode']=='fixed'),key=lambda r:int(r['extra_shadow_pixels']))
j=int(case['frame'])
m0=cv2.imread(str(base/'off'/f'{j:05}.png'),0)
m1=cv2.imread(str(base/'fixed'/f'{j:05}.png'),0)
overlay=frame(j)
overlay[(m1>0)&(m0==0)]=(32,72,255)
cv2.imwrite(str(dest/'lag.png'),overlay)
r=Presentation()
r.slide_width=Inches(13.333)
r.slide_height=Inches(7.5)
def text(s,x,y,w,h,value,size,color=(30,53,67)):
    tf=s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    tf.word_wrap=True
    tf.text=value
    for p in tf.paragraphs:
        p.font.name='Microsoft YaHei'
        p.font.size=Pt(size)
        p.font.color.rgb=RGBColor(*color)
def slide(title,note):
    s=r.slides.add_slide(r.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb=RGBColor(245,248,249)
    text(s,.65,.4,12,.8,title,32)
    text(s,.7,6.87,11.9,.4,'Video Magic Eraser  /  '+str(len(r.slides)),12,(65,102,121))
    s.notes_slide.notes_text_frame.text=note
    return s
def pictures(s,items):
    for x,(name,label) in zip((1.1,5.15,9.2),items):
        s.shapes.add_picture(str(dest/f'{name}.png'), Inches(x), Inches(1.5), width=Inches(2.6), height=Inches(4.35))
        text(s,x,5.95,3.5,.55,label,16)
def chart(s,x,y,w,h,title,values):
    data=CategoryChartData()
    data.categories=['关闭','固定','自适应']
    data.add_series(title,values)
    ch=s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h),data).chart
    ch.has_title=True
    ch.chart_title.text_frame.text=title
    ch.plots[0].has_data_labels=True
s=slide('视频目标与关联阴影联合移除','我负责修复后端和时序融合。下面展示同源实拍对照、失效案例与一次 GPU 实测。')
text(s,.9,2,11,2,'成员 B · 视频修复与时序一致性\nOpenCV、ProPainter 与阴影评分融合',26)
s=slide('同一掩码下的两种修复后端','左边是第 95 帧原图，中间是 Telea，右边是 ProPainter。上游 MP4 导出把宽度从 180 调整到 192，画面仅作定性展示。')
pictures(s,[('original','原帧 · 95'),('opencv','OpenCV Telea'),('propainter','ProPainter FP16')])
s=slide('在当前帧坐标系采样历史掩码','左图的色相表示反向光流方向，亮度表示相对幅值。中图白色表示通过边界、一致性与灰度差检查。右图是对齐到当前帧的上一帧联合掩码。')
pictures(s,[('flow','反向光流'),('valid','有效区'),('aligned','对齐后的历史掩码')])
s=slide('固定权重降低时序差，也保留更多历史像素','112 帧有效覆盖率 83.12%。掩码被映射为二值代理评分。时序 MAE 衡量与对齐历史的差异，真实精度需要人工像素标注。')
chart(s,.7,1.55,6,4.65,'时序 MAE × 1000',[1.488,.883,1.144])
chart(s,6.8,1.55,5.8,4.65,'仅融合后过阈值的像素累计',[0,725,69])
s=slide('低覆盖或阴影消失时重置历史','红色标出固定模式新增到联合掩码的像素。此处需要人工核对其是否属于残留阴影。切镜和大位移目前通过合成输入测试。')
s.shapes.add_picture(str(dest/'lag.png'), Inches(.9), Inches(1.5), width=Inches(2.65),height=Inches(4.7))
text(s,4.1,1.75,8,4,f'第 {j} 帧 · 红色为固定融合额外纳入的区域\n\n6 帧触发低覆盖重置\n8 帧触发阴影缺失重置\n覆盖率低于 35% 时直接使用当前评分',22)
s=slide('24 帧 ProPainter 推理耗时与峰值显存','显卡为 RTX 4060 Laptop。输入 180×320，FP16，分段长度 24。耗时包含加载、推理、编码，各模式只测一次。')
chart(s,.7,1.45,7.15,4.9,'推理脚本耗时（秒）',[31.27,41.66,28.42])
text(s,8.25,1.9,4.3,4.2,'峰值已分配\n654.46 MiB\n\n峰值已保留\n980 MiB\n\n三档配置实测相同',21)
r.save(str(dest/'member-b-defense.pptx'))
assert len(Presentation(str(dest/'member-b-defense.pptx')).slides)==6
print(j)
