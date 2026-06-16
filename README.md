# Training Monitor

Monitor training with live loss curves.

## Usage
```python
from monitor import TrainingMonitor
m = TrainingMonitor()
for step in range(1000):
    m.log_step(step, loss)
m.plot()
```
