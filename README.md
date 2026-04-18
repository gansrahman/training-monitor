# Training Monitor
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/) [![PyTorch](https://img.shields.io/badge/pytorch-2.0+-ee4c2c.svg)](https://pytorch.org/) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Monitor training with live loss curves.

## Usage
```python
from monitor import TrainingMonitor
m = TrainingMonitor()
for step in range(1000):
    m.log_step(step, loss)
m.plot()
```
