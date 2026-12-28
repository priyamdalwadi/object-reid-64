"""Local-only desktop guide. Importing and launching never open a camera."""
import os, random, threading, queue, time
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import ttk
import cv2
from PIL import Image,ImageTk
from threadpoolctl import threadpool_limits
from camera_core import Engine,Session,center,segment,metrics

BG='#101d2b'
INK='#f1f7fc'
MUTED='#afc4d9'
MINT='#65e2be'
WARN='#ffc883'

class App:
    storage='No images saved'
    engine_class=Engine
    session_class=Session
    compare=False
    def __init__(self,root,folder='sessions',opener=cv2.VideoCapture):
        self.root=root
        self.folder=Path(folder)
        self.opener=opener
        self.engine=self.cam=self.session=self.frame=None
        self.last=0
        self.failures=0
        self.messages=queue.Queue()
        root.title('Object memory   /   YOLO comparison' if self.compare else 'Object memory   /   Camera lab')
        root.configure(bg=BG)
        root.resizable(False,False)
        root.protocol('WM_DELETE_WINDOW',self.close)
        root.bind('<Escape>',lambda e:self.close())
        self.space_down=False
        root.bind_class('CaptureOnce','<KeyPress-space>',self.space)
        root.bind_class('CaptureOnce','<KeyRelease-space>',self.release_key)
        root.bind('<FocusOut>',self.release_key)
        def label(parent,text,size=11,color=INK,bold=False,**opts):
            return tk.Label(parent,text=text,bg=BG,fg=color,font=('Segoe UI',size,'bold' if bold else 'normal'),
                            justify='left',anchor='w',**opts)
        def button(parent,name,command,primary=False):
            return tk.Button(parent,text=name,command=command,font=('Segoe UI',11,'bold'),relief='flat',
                             bg=MINT if primary else '#254058',fg=BG if primary else INK,
                             activebackground='#92efd5',disabledforeground='#75879a',bd=0,padx=15,pady=8,cursor='hand2')
        top=tk.Frame(root,bg=BG)
        top.pack(fill='x',padx=22,pady=(16,10))
        label(top,'OBJECT MEMORY   /   THREE METHODS' if self.compare else 'OBJECT MEMORY   /   LIVE PILOT',11,MINT,True).pack(side='left')
        self.state=label(top,'CAMERA OFF',10,MUTED,True)
        self.state.pack(side='right')
        body=tk.Frame(root,bg=BG)
        body.pack(padx=22)
        self.canvas=tk.Canvas(body,width=512,height=384,bg='#07101b',highlightthickness=0)
        self.canvas.grid(row=0,column=0)
        side=tk.Frame(body,bg=BG,width=330,height=384)
        side.grid(row=0,column=1,padx=(22,0))
        side.pack_propagate(False)
        self.mode=label(side,'SETUP   /   20 CAPTURES',10,MINT,True)
        self.title=label(side,'Prepare the scene',18,INK,True,wraplength=324)
        self.help=label(side,'',11,MUTED,wraplength=316)
        self.progress=ttk.Progressbar(side,maximum=20,length=320)
        self.info=label(side,'',10,WARN,wraplength=316)
        for widget in [self.mode,self.progress,self.title,self.help,self.info]:
            widget.pack(fill='x',pady=(0,10))
        self.last_result=label(side,'',10,MINT,True,wraplength=316)
        self.last_result.pack(side='bottom',fill='x')
        controls=tk.Frame(root,bg=BG)
        controls.pack(fill='x',padx=22,pady=(16,8))
        label(controls,'Camera',10,MUTED).pack(side='left')
        self.device=ttk.Combobox(controls,values=list(range(10)),state='readonly',width=3,font=('Segoe UI',11))
        self.device.current(0)
        self.device.pack(side='left',padx=8)
        self.start=button(controls,'Start camera',self.open)
        self.start.pack(side='left')
        self.stop=button(controls,'Stop',self.cancel)
        self.stop.pack(side='left',padx=8)
        self.capture=button(controls,'Capture    [Space]',self.take,True)
        self.capture.pack(side='right')
        self.report=button(controls,'Results',self.results)
        self.report.pack(side='right',padx=10)
        label(root,f'Local only    /    {self.storage}    /    64 bytes per object per method    /    Esc closes the camera and app',10,MUTED).pack(anchor='w',padx=22,pady=(0,14))
        for w in (root,self.start,self.stop,self.device,self.capture,self.report):
            w.bindtags(("CaptureOnce",*w.bindtags()))
        self.idle()
        self.root.after(40,self.loop)

    def idle(self,msg=''):
        self.mode.config(text='SETUP   /   20 CAPTURES')
        self.title.config(text='Prepare the scene')
        self.help.config(text='Choose two similar objects, A and B, and one unfamiliar object, C. Keep C out of enrollment.\n\nFix the camera above a plain surface at an angle that shows the sides. Mark the center and use the printed rotation guide.')
        self.info.config(text=msg or 'Select the camera index, then start. Try 1 if 0 shows the wrong camera.')
        self.last_result.config(text='')
        self.progress['value']=0
        self.canvas.delete('all')
        self.canvas.create_text(256,190,text='Camera off',fill=MUTED,font=('Segoe UI',16))
        self.buttons(False)

    def buttons(self,on):
        self.state.config(text='LIVE   /   LOCAL' if on else 'CAMERA OFF',fg=MINT if on else MUTED)
        self.device.config(state='disabled' if on else 'readonly')
        self.start.config(state='disabled' if on else 'normal')
        self.stop.config(state='normal' if on else 'disabled')
        self.capture.config(state='normal' if on else 'disabled')

    def load(self):
        try:
            self.messages.put(self.engine_class())
        except Exception as e:self.messages.put(e)

    def open(self):
        if self.cam is not None:return
        if self.engine is None:
            self.start.config(state='disabled')
            self.device.config(state='disabled')
            self.info.config(text='Loading local models. Camera still off…')
            threading.Thread(target=self.load,daemon=True).start()
            return
        try:
            self.cam=self.opener(int(self.device.get()))
            if not self.cam.isOpened():raise RuntimeError('Cannot open camera. Close other camera apps, check permissions or try a different index.')
            self.session=self.session_class(self.engine,self.folder/datetime.now().strftime('%Y%m%d-%H%M%S-%f'),random.SystemRandom().randrange(2**32))
            self.failures=0
            self.last_result.config(text='')
            self.buttons(True)
            self.show_step()
        except Exception as e:self.cancel(str(e))

    def show_step(self):
        stage,light,label,angle=self.session.task
        self.progress['value']=self.session.index
        self.mode.config(text=f'{self.session.index+1:02d} / 20    {light.upper()}')
        if stage=='empty':
            title='Empty background'
            helptext={'Room light':'Turn on normal room lighting.',
                'Changed room light':'Change the bulb brightness or switch to a different room light. Keep the surface visible.',
                'Steady flashlight':'Add a stationary flashlight from the side. Keep the beam in place.'}[light]
            helptext+=' Remove all objects and hands. Keep the guide in place. Wait for exposure to settle before capturing.'
        else:
            title=('Enroll' if stage=='enroll' else 'Test')+f'  {label}   ·   {angle}°'
            helptext='Rotate the object itself to this mark, measured from its original front. Keep the center fixed. Remove your hands and check the green outline.'
            if label=='C':helptext+=' C is the unfamiliar object.'
        self.title.config(text=title)
        self.help.config(text=helptext)
        self.info.config(text='Wait for a clear preview.',fg=WARN)
        self.frame=None
        self.last=time.monotonic()

    def preview(self):
        ok,frame=self.cam.read()
        if not ok or frame is None:
            self.frame=None
            self.failures+=1
            if self.failures>=20:self.cancel('Camera stopped delivering frames. Try another index.')
            return
        self.failures=0
        self.frame=center(frame)
        display=self.frame.copy()
        reason=''
        if self.session.bg is not None:
            mask,reason=segment(self.frame,self.session.bg)
            contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(display,contours,-1,(40,165,255) if reason else (90,245,120),1)
        self.info.config(text=reason or ('Capture when the scene is empty.' if self.session.bg is None else 'Capture only if the outline follows the object.'),fg=WARN if reason else MINT)
        preview=Image.fromarray(cv2.cvtColor(display,cv2.COLOR_BGR2RGB)).resize((512,384))
        self.photo=ImageTk.PhotoImage(preview)
        self.canvas.delete('all')
        self.canvas.create_image(0,0,image=self.photo,anchor='nw')
        self.canvas.create_line(248,192,264,192,fill='white')
        self.canvas.create_line(256,184,256,200,fill='white')

    def loop(self):
        if not self.messages.empty():
            item=self.messages.get()
            if isinstance(item,Exception):self.idle(str(item))
            else:
                self.engine=item
                self.open()
        if self.cam is not None:
            try:self.preview()
            except Exception as e:self.cancel(str(e))
        self.root.after(40,self.loop)

    def space(self,event):
        if not self.space_down:
            self.space_down=True
            if self.cam is not None:self.take()
        return 'break'

    def release_key(self,event):
        self.space_down=False
        return 'break'

    def take(self):
        if self.cam is None or self.frame is None or time.monotonic()-self.last<.8:return
        try:
            r=self.session.take(self.frame)
            self.last=time.monotonic()
            if r['invalid']:
                self.last_result.config(text='Invalid capture recorded. Retry this step.')
                return
            self.last_result.config(text=f"Step {r['step']} saved. "+('Prediction hidden until finish.' if r['prediction'] else ''))
            if self.session.task:self.show_step()
            else:self.finish()
        except Exception as e:self.cancel(str(e))

    def release(self):
        if self.cam is not None:self.cam.release()
        self.cam=self.frame=self.session=None
        self.photo=None
        self.buttons(False)

    def cancel(self,msg='Stopped. Any partial scores are in Results.'):
        self.release()
        self.idle(msg)

    def finish(self):
        m=metrics(self.session.rows)
        self.release()
        self.canvas.delete('all')
        self.canvas.create_text(256,175,text=f"{m['recognized']} / {m['known']}",font=('Segoe UI',40,'bold'),fill=MINT)
        self.canvas.create_text(256,230,text='Known objects recognized',font=('Segoe UI',14),fill=INK)
        self.progress['value']=20
        self.mode.config(text='COMPLETE   /   LOCAL RESULTS')
        self.title.config(text='Pilot finished')
        self.help.config(text=f"Wrong known ID     {m['wrong_id']} / {m['known']}\nLook-alike crossings     {m['direct_crossings']} / {m['known']}\nUnfamiliar accepts     {m['false_accepts']} / {m['unfamiliar']}\nInvalid attempts     {m['invalid_attempts']}")
        self.info.config(text='Results opens your local CSV and summary folders. Nine tests cannot establish a 1% error rate.')
        self.last_result.config(text='Start again for a new session.')

    def results(self):
        self.folder.mkdir(exist_ok=True,parents=True)
        os.startfile(str(self.folder.resolve()))

    def close(self):
        self.release()
        self.root.destroy()

if __name__=='__main__':
    os.chdir(Path(__file__).resolve().parent)
    root=tk.Tk()
    app=App(root)
    with threadpool_limits(1):root.mainloop()
