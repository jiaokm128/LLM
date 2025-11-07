import math
import torch
import random
import numpy as np
from matplotlib import pyplot as plt
from pathlib import Path

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

class WarmupCosineScheduler(torch.optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, warmup_steps, max_steps, last_epoch=-1):
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        step = max(1, self.last_epoch)
        lrs = []
        for base_lr in self.base_lrs:
            if step < self.warmup_steps:
                lr = base_lr * step / self.warmup_steps
            else:
                progress = (step - self.warmup_steps) / max(1, self.max_steps - self.warmup_steps)
                lr = 0.5 * base_lr * (1 + math.cos(math.pi * progress))
            lrs.append(lr)
        return lrs

def plot_loss(curve, out_png):
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    plt.figure()
    plt.plot(curve, label='train loss')
    plt.xlabel('Step')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(out_png, bbox_inches='tight')
    plt.close()
