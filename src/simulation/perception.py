import numpy as np
from collections import deque
class PerceptionPipeline:
    def __init__(self,cfg):
        self.fps            = cfg["fps"]               # 120
        self.delay_frames   = cfg["delay_frames"]      # 2
        self.detection_prob = cfg["detection_prob"]    # 0.95
        self.noise_std      = cfg["noise_std"]         # 0.010
        self.frame_dt=1.0/self.fps
        self.rng=np.random.default_rng(seed=0)
        self.buffer=deque(maxlen=self.delay_frames+1)
    def _sample(self, true_pos):

        
        if self.rng.random()<self.detection_prob:
            pos = np.asarray(true_pos, dtype=float)
            noise = self.rng.normal(0.0, self.noise_std, size=3)
            return (pos + noise).copy()
        else:
            return None
    def step(self,true_pos):
        self.buffer.append(self._sample(true_pos))
        if len(self.buffer)<=self.delay_frames:
            return None
        else:
            old=self.buffer[0]
            if old is None:
                return None
            else:
                return old.copy()

    def reset(self):
        """清空延迟队列（新的一球开始时调用，否则会吐出上一球的位置）。"""
        self.buffer.clear()
