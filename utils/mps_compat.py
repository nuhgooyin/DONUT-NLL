# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Workarounds for running on Apple Silicon (MPS). No-ops elsewhere.

The model intentionally runs some layers on empty tensors (e.g. the history
pass over all-but-the-last token, which is empty for t_hist=11, t_per_tok=10).
MPS (torch 2.5) crashes in ReLU's backward on empty tensors, so ReLU skips them.
"""
import torch
import torch.nn as nn


def apply_mps_workarounds() -> None:
    if not torch.backends.mps.is_available() or torch.cuda.is_available():
        return
    if getattr(nn.ReLU, '_empty_safe', False):
        return
    relu_forward = nn.ReLU.forward

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if input.numel() == 0:
            return input
        return relu_forward(self, input)

    nn.ReLU.forward = forward
    nn.ReLU._empty_safe = True
