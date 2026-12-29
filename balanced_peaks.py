"""From CameraLab after peak_training."""
from peak_training import Peak,run,threadpool_limits


class Balanced(Peak):
    arms=('type15','type_equal15','type_every15',
          'pooled15','pooled_equal15','pooled_every15')


if __name__=='__main__':
    with threadpool_limits(1):
        run(Balanced,'balanced-peaks','peak-training',('type15','pooled15'))
