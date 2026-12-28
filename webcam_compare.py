"""Start with python webcam_compare.py. No camera access before Start."""
import os
import math
from pathlib import Path
import cv2
from PIL import Image,ImageTk
from threadpoolctl import threadpool_limits
from webcam import App,tk,INK,MINT,MUTED,WARN
from camera_core import center
from compare_camera import ARMS,ComparisonEngine,CompareSession,summary

LABELS=('Background','YOLO box','YOLO mask')
COLORS=('#f9c87b','#84bdff','#65e2be')

def guide_point(angle, radius):
    """Clockwise in canvas coordinates, starting at six o'clock."""
    a=math.radians(angle)
    return 256-radius*math.sin(a),120+radius*math.cos(a)

def draw_guide(canvas,angle):
    # Canvas items only. Never draw into a model input or thumbnail.
    for tick in range(0,360,10):
        start=guide_point(tick,99 if tick%30==0 else 104)
        end=guide_point(tick,109)
        canvas.create_line(*start,*end,fill='#101925',width=3)
        canvas.create_line(*start,*end,fill='white')
    for color,width,shape in [('#101925',6,(16,19,8)),('#ffdf52',3,(13,16,6))]:
        canvas.create_line(*guide_point(angle,10),*guide_point(angle,109),
                           arrow='last',arrowshape=shape,fill=color,width=width)
    canvas.create_text(463,99,text='TARGET',fill=MUTED,font=('Segoe UI',9,'bold'))
    canvas.create_text(463,125,text=f'{angle}°',fill='#ffdf52',font=('Segoe UI',17,'bold'))
    canvas.create_text(463,153,text='0° ↓',fill=INK,font=('Segoe UI',10))

class CompareApp(App):
    engine_class=ComparisonEngine
    session_class=CompareSession
    compare=True

    def idle(self,msg=''):
        super().idle(msg)
        self.canvas.delete('all')
        self.canvas.create_text(256,133,text='One frame. Three methods.',font=('Segoe UI',18,'bold'),fill=INK)
        for i,label in enumerate(LABELS):
            self.canvas.create_text(86+170*i,192,text=label,font=('Segoe UI',11,'bold'),fill=COLORS[i])
        self.canvas.create_text(256,252,text='Camera off   /   64 bytes each',font=('Segoe UI',11),fill=MUTED)

    def show_step(self):
        super().show_step()
        if self.session.task[0]!='empty':
            self.help.config(text='Center on the cross. Point the same part along the yellow arrow. Angles are screen estimates. Remove hands. Capture once even on a miss.')
        self.thumbs=[]

    def preview(self):
        ok,frame=self.cam.read()
        if not ok or frame is None:
            self.frame=None
            self.failures+=1
            if self.failures>=20:self.cancel('Camera stopped delivering frames. Try another index.')
            return
        self.failures=0
        self.frame=center(frame)
        empty=self.session.bg is None
        fronts,name,conf=({},'',None) if empty else self.session.analyze(self.frame)
        canvas=self.canvas
        canvas.delete('all')
        rgb=cv2.cvtColor(self.frame,cv2.COLOR_BGR2RGB)
        self.photo=ImageTk.PhotoImage(Image.fromarray(rgb).resize((320,240)))
        canvas.create_image(256,120,image=self.photo)
        if self.session.task[0]!='empty':
            draw_guide(canvas,self.session.task[3])
        canvas.create_line(248,120,264,120,fill='white')
        canvas.create_line(256,112,256,128,fill='white')
        self.thumbs=[]
        for i,arm in enumerate(ARMS):
            x=86+170*i
            canvas.create_text(x,256,text=LABELS[i],font=('Segoe UI',10,'bold'),fill=COLORS[i])
            mask=None if empty else fronts[arm][0]
            if mask is None:
                canvas.create_text(x,320,text='Waiting' if empty else 'Miss',font=('Segoe UI',11),
                                   fill=MUTED if empty else WARN)
            else:
                thumb=ImageTk.PhotoImage(Image.fromarray(rgb*mask[...,None]).resize((144,108)))
                self.thumbs.append(thumb)
                canvas.create_image(x,324,image=thumb)
        if empty:
            msg='Capture the empty scene with the guide in place.'
        elif conf is None:
            msg='No YOLO target. If centered, capture to record the miss.'
        else:
            msg=f'YOLO found {name} ({conf:.0%}). Class is not used for identity.'
        self.info.config(text=msg,fg=MINT if conf is not None or empty else WARN)

    def release(self):
        super().release()
        self.thumbs=[]
        self.engine=None

    def finish(self):
        data=summary(self.session.rows)
        self.release()
        c=self.canvas
        c.delete('all')
        c.create_text(22,36,text='Pilot results',anchor='w',fill=INK,font=('Segoe UI',19,'bold'))
        for x,text in zip([82,210,316,435],['Method','Known hits','Scored C','False accepts']):
            c.create_text(x,98,text=text,fill=MUTED,font=('Segoe UI',10))
        for i,arm in enumerate(ARMS):
            r=data[arm]
            vals=[LABELS[i],f"{r['recognized']}/{r['known']}",f"{r['unfamiliar_scored']}/{r['unfamiliar']}",
                  f"{r['false_accepts']}/{r['unfamiliar_scored']}" if r['unfamiliar_scored'] else 'N/A']
            for x,text in zip([82,210,316,435],vals):
                c.create_text(x,146+52*i,text=text,fill=COLORS[i],font=('Segoe UI',11,'bold'))
        c.create_text(22,320,anchor='w',text='Missed detections count against known hits.\nUnscored C trials cannot establish rejection.',font=('Segoe UI',11),fill=MUTED)
        self.progress['value']=20
        self.mode.config(text='COMPLETE   /   LOCAL RESULTS')
        self.title.config(text='Enrollment coverage')
        self.help.config(text='\n'.join(f"{label}    {data[a]['enrolled']}/2 objects" for label,a in zip(LABELS,ARMS)))
        self.info.config(text='Open Results for the three score logs in one CSV and a JSON summary. Nine trials are a pilot only.')
        self.last_result.config(text='Camera off. Start again for a new session.')

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--guard',action='store_true')
    guard=parser.parse_args().guard
    os.chdir(Path(__file__).resolve().parent)
    root=tk.Tk()
    app=CompareApp(root,'sessions/guard' if guard else 'sessions/compare')
    if guard:
        from compare_camera import GuardEngine
        app.engine_class=GuardEngine
    root.title('Object memory   /   YOLO comparison   /   Angle guide' + ('   /   Brightness guard' if guard else ''))
    with threadpool_limits(1):root.mainloop()
