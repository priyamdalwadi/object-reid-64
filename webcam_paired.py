"""Opt-in local recording with automatic replay after camera release."""
import os
from pathlib import Path
from threadpoolctl import threadpool_limits
from webcam_compare import CompareApp, tk, ARMS, LABELS, MINT, INK, MUTED
from compare_camera import GuardEngine
from paired_replay import RecordingSession


class PairedApp(CompareApp):
    engine_class = GuardEngine
    session_class = RecordingSession
    storage = 'Captures saved as PNGs'
    direction = 'Face up, power off. Aim the gap between the grips along the arrow.'

    def idle(self, msg=''):
        super().idle(msg)
        self.title.config(text='Record and replay')
        names = '\n'.join(f'{key}   {name}' for key,name in self.session_class.objects.items())
        self.help.config(text='Save 20 stills locally. Both algorithms will score the same images after the camera closes.\n\n'+names+' (unseen)')
        self.canvas.create_text(256,290,text='Original + brightness guard',fill=MINT,font=('Segoe UI',12,'bold'))

    def show_step(self):
        super().show_step()
        stage, _, label, angle = self.session.task
        if stage == 'empty':
            return
        name = self.session_class.objects[label]
        self.title.config(text=f'{name}   {angle}°', font=('Segoe UI',15,'bold'))
        part = 'Point the handle along the arrow.' if label == 'A' else self.direction
        self.help.config(text=f'{stage.title()} {label}   /   {part} Center on the cross and remove hands. Hold still until the step changes.')

    def finish(self):
        session = self.session
        self.release()
        self.canvas.delete('all')
        self.title.config(text='Scoring both layouts')
        self.mode.config(text='20 SAVED   /   CAMERA OFF')
        self.help.config(text='Verifying the local PNGs and replaying the same frames.')
        self.info.config(text='')
        self.progress['value'] = 20
        self.root.update_idletasks()
        data = session.replay()
        c = self.canvas
        def label(x,y,text,color=INK,size=11):
            c.create_text(x,y,text=text,fill=color,font=('Segoe UI',size,'bold'))
        label(256,33,'Same-frame comparison',INK,17)
        for x,t in zip((90,246,410),('Method','Original','Guard')):
            label(x,87,t,MINT)
        for i,arm in enumerate(ARMS):
            y = 136+i*62
            label(90,y,LABELS[i])
            for x,mode in ((246,'original'),(410,'guard')):
                r = data[mode][arm]
                n = r['unfamiliar_scored']
                fa = str(r['false_accepts'])+'/'+str(n) if n else 'N/A'
                label(x,y,str(r['recognized'])+'/6    |    '+fa)
        label(256,317,'Known hits   |   False accepts / scored C',MUTED,10)
        label(256,347,'N/A means no scored C trials.',MUTED,10)
        self.mode.config(text='COMPLETE   /   LOCAL RESULTS')
        self.title.config(text='Both replays saved')
        self.help.config(text='Results opens the recordings folder. Each session contains the 20 PNGs, manifest, two score logs and paired summary.')
        self.info.config(text='Missed detections count against known hits. Unscored trials for C are inconclusive.')
        self.last_result.config(text='Camera off. No images uploaded.')


class ShoeSession(RecordingSession):
    objects = {'A':'Mug', 'B':'Left shoe', 'C':'Right shoe'}


class ShoeApp(PairedApp):
    session_class = ShoeSession
    direction = 'Use your own left/right. Sole down, toe along the arrow.'


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--shoes', action='store_true')
    shoes = parser.parse_args().shoes
    os.chdir(Path(__file__).resolve().parent)
    root = tk.Tk()
    app = ShoeApp(root,'sessions/shoes') if shoes else PairedApp(root,'sessions/paired')
    root.title('Object memory   /   Shoe recording' if shoes else 'Object memory   /   Paired local recording')
    with threadpool_limits(1):
        root.mainloop()
