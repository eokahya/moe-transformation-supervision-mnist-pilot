"""Six-arm model family with explicit, stream-based initialisation.

Initialisation: every weight and bias is drawn from U(-1/sqrt(fan_in), 1/sqrt(fan_in))
(the PyTorch default for Linear/Conv2d) using a named CPU generator, so pairing is exact:

  init/gate        -> gate of U, S, Cwide, Csmall (identical across those arms)
  init/expert{e}   -> expert e of U and S (U == S exactly; experts mutually distinct)
                      expert0 stream also gives Csmall's h (== S expert0) and the conv
                      trunk of Cwide, Baux and Bplain (stream consumed conv1 -> conv2 -> head)
  init/cwide_mlp   -> Cwide's 1568->49->10 layers
  init/b_mlp       -> Baux/Bplain 1568->112 hidden and 112->10 class head (identical)
  init/b_rothead   -> Baux's 112->4 rotation head
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import EXPECTED_COMPONENT_PARAMS, EXPECTED_PARAMS, N_CLASSES, N_EXPERTS, N_TRANSFORMS
from .rng import generator, state_sha256


class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(28 * 28, 128)
        self.fc2 = nn.Linear(128, N_EXPERTS)

    def forward(self, x, feats=None):
        h = F.relu(self.fc1(x.flatten(1)))
        if feats is not None:
            feats.append(("gate.hidden", h))
        return self.fc2(h)


class ConvTrunk(nn.Module):
    """Conv3x3 pad1 1->16, ReLU, pool2, Conv3x3 pad1 16->32, ReLU, pool2, flatten -> 1568."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)

    def forward(self, x, feats=None, prefix=""):
        a = F.max_pool2d(F.relu(self.conv1(x)), 2)
        if feats is not None:
            feats.append((prefix + "conv1", a))
        b = F.max_pool2d(F.relu(self.conv2(a)), 2).flatten(1)
        if feats is not None:
            feats.append((prefix + "conv2", b))
        return b


class ExpertCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = ConvTrunk()
        self.head = nn.Linear(32 * 7 * 7, N_CLASSES)

    def forward(self, x, feats=None, prefix=""):
        return self.head(self.trunk(x, feats, prefix))


class WideClassifier(nn.Module):
    """Cwide's shared h: conv trunk, 1568->49 ReLU, 49->10."""

    def __init__(self, hidden=49):
        super().__init__()
        self.trunk = ConvTrunk()
        self.fc1 = nn.Linear(32 * 7 * 7, hidden)
        self.fc2 = nn.Linear(hidden, N_CLASSES)

    def forward(self, x, feats=None, prefix=""):
        h = F.relu(self.fc1(self.trunk(x, feats, prefix)))
        if feats is not None:
            feats.append((prefix + "fc1", h))
        return self.fc2(h)


class IndependentMoE(nn.Module):
    """U and S: raw-pixel gate and four independent CNN experts, all evaluated densely."""

    kind = "moe"
    experts_executed = N_EXPERTS

    def __init__(self):
        super().__init__()
        self.gate = Gate()
        self.experts = nn.ModuleList([ExpertCNN() for _ in range(N_EXPERTS)])

    def forward(self, x, collect=False):
        feats = [] if collect else None
        z = self.gate(x, feats)
        lg = torch.stack([e(x, feats, f"experts.{i}.") for i, e in enumerate(self.experts)], dim=1)
        out = {"gate_logits": z, "expert_logits": lg}
        if collect:
            out["features"] = feats
        return out


class TiedMoE(nn.Module):
    """Cwide / Csmall: expert e logits = h(rot90(x, -e)); one batched pass of h over 4B images."""

    kind = "moe"
    experts_executed = N_EXPERTS  # h is applied four times per input

    def __init__(self, wide):
        super().__init__()
        self.gate = Gate()
        self.h = WideClassifier(49) if wide else ExpertCNN()

    def forward(self, x, collect=False):
        feats = [] if collect else None
        b = x.shape[0]
        z = self.gate(x, feats)
        xs = torch.cat([torch.rot90(x, -e, dims=(-2, -1)) for e in range(N_EXPERTS)], dim=0)
        logits = self.h(xs, feats, "h.").view(N_EXPERTS, b, N_CLASSES).transpose(0, 1)
        out = {"gate_logits": z, "expert_logits": logits}
        if collect:
            out["features"] = feats
        return out


class SingleCNN(nn.Module):
    """Baux / Bplain: conv trunk, 1568->112 ReLU, class head (+ rotation head for Baux)."""

    kind = "single"
    experts_executed = 1

    def __init__(self, rot_head):
        super().__init__()
        self.trunk = ConvTrunk()
        self.hidden = nn.Linear(32 * 7 * 7, 112)
        self.class_head = nn.Linear(112, N_CLASSES)
        self.rot_head = nn.Linear(112, N_TRANSFORMS) if rot_head else None

    def forward(self, x, collect=False):
        feats = [] if collect else None
        z = F.relu(self.hidden(self.trunk(x, feats, "trunk.")))
        if collect:
            feats.append(("hidden", z))
        out = {"class_logits": self.class_head(z)}
        if self.rot_head is not None:
            out["rot_logits"] = self.rot_head(z)
        if collect:
            out["features"] = feats
        return out


def _init_layer(layer, g, done):
    fan_in = layer.weight[0].numel()
    bound = 1.0 / math.sqrt(fan_in)
    with torch.no_grad():
        layer.weight.uniform_(-bound, bound, generator=g)
        layer.bias.uniform_(-bound, bound, generator=g)
    done.add(id(layer.weight))
    done.add(id(layer.bias))


def _init_gate(gate, seed, done):
    g = generator(seed, "init/gate")
    _init_layer(gate.fc1, g, done)
    _init_layer(gate.fc2, g, done)


def _init_conv_trunk(trunk, g, done):
    _init_layer(trunk.conv1, g, done)
    _init_layer(trunk.conv2, g, done)


def _init_expert(expert, seed, e, done):
    g = generator(seed, f"init/expert{e}")
    _init_conv_trunk(expert.trunk, g, done)
    _init_layer(expert.head, g, done)


def build_model(arm, seed):
    """Construct an arm on CPU (float32) with explicit stream-based init; global RNG untouched."""
    with torch.random.fork_rng(devices=[]):
        if arm in ("U", "S"):
            model = IndependentMoE()
        elif arm == "Cwide":
            model = TiedMoE(wide=True)
        elif arm == "Csmall":
            model = TiedMoE(wide=False)
        elif arm == "Baux":
            model = SingleCNN(rot_head=True)
        elif arm == "Bplain":
            model = SingleCNN(rot_head=False)
        else:
            raise ValueError(f"unknown arm {arm}")

    done = set()
    if arm in ("U", "S"):
        _init_gate(model.gate, seed, done)
        for e, expert in enumerate(model.experts):
            _init_expert(expert, seed, e, done)
    elif arm == "Csmall":
        _init_gate(model.gate, seed, done)
        _init_expert(model.h, seed, 0, done)
    elif arm == "Cwide":
        _init_gate(model.gate, seed, done)
        _init_conv_trunk(model.h.trunk, generator(seed, "init/expert0"), done)
        g = generator(seed, "init/cwide_mlp")
        _init_layer(model.h.fc1, g, done)
        _init_layer(model.h.fc2, g, done)
    else:
        _init_conv_trunk(model.trunk, generator(seed, "init/expert0"), done)
        g = generator(seed, "init/b_mlp")
        _init_layer(model.hidden, g, done)
        _init_layer(model.class_head, g, done)
        if model.rot_head is not None:
            _init_layer(model.rot_head, generator(seed, "init/b_rothead"), done)

    missing = [n for n, p in model.named_parameters() if id(p) not in done]
    if missing:
        raise RuntimeError(f"{arm}: parameters without explicit init: {missing}")
    n = count_params(model)
    if n != EXPECTED_PARAMS[arm]:
        raise AssertionError(f"{arm}: {n} parameters != expected {EXPECTED_PARAMS[arm]}")
    if hasattr(model, "gate"):
        assert count_params(model.gate) == EXPECTED_COMPONENT_PARAMS["gate"]
    model.arm = arm
    return model


def count_params(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def identity_hashes(model):
    """Hashes of the full initial state and of each pairing-relevant component."""
    sd = {k: v for k, v in model.state_dict().items()}
    out = {"full": state_sha256(sd)}
    groups = {}
    for k, v in sd.items():
        top = k.split(".")[0]
        if top == "experts":
            top = "experts." + k.split(".")[1]
        groups.setdefault(top, {})[k] = v
    for name, sub in groups.items():
        # strip prefixes so identical sub-modules in different arms hash the same
        stripped = {k.split(".", 2 if name.startswith("experts.") else 1)[-1]: v for k, v in sub.items()}
        out[name] = state_sha256(stripped)
    return out
