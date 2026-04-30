from __future__ import annotations

import torch.nn as nn


class BaseModel(nn.Module):
    def encode(self, x):
        raise NotImplementedError

    def decode(self, z):
        raise NotImplementedError
