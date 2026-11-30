"""Scalar logging to CSV (always) and TensorBoard (if installed). Headless-safe for ROSIE."""
from pathlib import Path
import csv
import time


class Logger:
    def __init__(self, out_dir, tensorboard=True):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._f = open(self.dir / "scalars.csv", "a", newline="")
        self._w = csv.writer(self._f)
        if self._f.tell() == 0:
            self._w.writerow(["time", "tag", "step", "value"])
        self.tb = None
        if tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.tb = SummaryWriter(str(self.dir / "tb"))
            except Exception:
                self.tb = None

    def scalar(self, tag, value, step):
        value = float(value)
        self._w.writerow([f"{time.time():.1f}", tag, int(step), value])
        if self.tb is not None:
            self.tb.add_scalar(tag, value, int(step))

    def flush(self):
        self._f.flush()
        if self.tb is not None:
            self.tb.flush()

    def close(self):
        self.flush()
        self._f.close()
        if self.tb is not None:
            self.tb.close()
