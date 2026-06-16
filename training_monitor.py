import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import deque

class TrainingMonitor:
    def __init__(self, window=100, save="curves.png"):
        self.losses = deque(maxlen=10000)
        self.gpu_mem = deque(maxlen=10000)
        self.window = window
        self.save = save
        self.best = float("inf")

    def log_step(self, step, loss):
        self.losses.append((step, loss))
        if torch.cuda.is_available():
            self.gpu_mem.append((step, torch.cuda.memory_allocated()/1024**3))
        if loss < self.best:
            self.best = loss
            return True
        return False

    def plot(self):
        fig, ax = plt.subplots(1, 2, figsize=(14, 5))
        if self.losses:
            s, l = zip(*self.losses)
            ax[0].plot(s, l, alpha=0.3, label="raw")
            if len(l) >= self.window:
                sm = [sum(l[i:i+self.window])/self.window for i in range(len(l)-self.window+1)]
                ax[0].plot(s[self.window-1:], sm, label="smoothed")
            ax[0].set_xlabel("Step")
            ax[0].set_ylabel("Loss")
            ax[0].legend()
        if self.gpu_mem:
            s, m = zip(*self.gpu_mem)
            ax[1].plot(s, m)
            ax[1].set_xlabel("Step")
            ax[1].set_ylabel("GPU GB")
        plt.tight_layout()
        plt.savefig(self.save)
        plt.close()
        print(f"Saved: {self.save}")

def demo():
    m = TrainingMonitor()
    for i in range(1000):
        loss = 1.0/(i+1) + 0.1*(0.5 - torch.rand(1).item())
        if m.log_step(i, loss) and i % 100 == 0:
            print(f"Step {i}: {loss:.4f} BEST")
    m.plot()

if __name__ == "__main__":
    demo()
