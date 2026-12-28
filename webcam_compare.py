"""Start with python webcam_compare.py. No camera access before Start."""
import os
from pathlib import Path
import cv2
from PIL import Image,ImageTk
from threadpoolctl import threadpool_limits
from webcam import App,tk,INK,MINT,MUTED,WARN
from camera_core import center
from compare_camera import ARMS,ComparisonEngine,CompareSession,summary

LABELS=('Background','YOLO box','YOLO mask')
COLORS=('#f9c87b','#84bdff','#65e2be')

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
            self.help.config(text='Use the original front as 0°. Keep the object upright over the cross. Remove your hands. Capture once even if a method misses.')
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
    os.chdir(Path(__file__).resolve().parent)
    root=tk.Tk()
    app=CompareApp(root,'sessions/compare')
    with threadpool_limits(1):root.mainloop()
