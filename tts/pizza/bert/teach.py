"""python -m pizza.bert.teach ROOT STEPS: a 3-layer, 256-wide BERT with a factored word table (30,000 x 64 x 256) learns bge-m3's word vectors (layers 12 and 18, each
layer-normalized, then standardized per dimension). What is matched is what Pizza reads: the student's layers 2 and 3, layer-normalized and averaged over a
word's pieces, through one linear map. In a fifth of the passages 17% of the words are hidden from the student only. Saves bert/ as an ordinary checkpoint."""

import json, math, sys, time
import numpy as np, torch
from pathlib import Path
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, BertConfig, BertModel

R = Path(sys.argv[1])
STEPS = int(sys.argv[2])
smoke = STEPS < 1000
BUDGET, RANK, D = 24000, 64, 256
YAP = 0.1
torch.manual_seed(0)
torch.set_float32_matmul_precision("high")
files = json.load(open(R / "text/packed/files.json"))
keep = ["yap", *files[-1:], *files[1:2]] if smoke else files
VOCAB = len(open(R / "bert/vocab.txt").readlines())


class Text:
    def __init__(s, names):
        z = [np.load(R / f"text/packed/{f}.npz") for f in names]
        s.n = np.concatenate([q["n"] for q in z]).astype(np.int64)
        s.x = {
            k: torch.from_numpy(np.concatenate([q[k] for q in z]).astype(np.int32 if k == "ti" else np.int16))
            for k in ("ti", "tw", "si", "sw")
        }
        s.o = np.concatenate((np.zeros((1, 3), np.int64), s.n.cumsum(0)))[:-1]

    def get(s, ids):
        out = []
        for c, (i, w, pad) in enumerate((("ti", "tw", 1), ("si", "sw", 0))):
            n, o = s.n[ids, c], s.o[ids, c]
            j = np.arange(-(-n.max() // 8) * 8)[None]
            real = torch.from_numpy(j < n[:, None])
            ix = torch.from_numpy(np.where(j < n[:, None], j + o[:, None], 0))
            out += [
                q.pin_memory().cuda(non_blocking=True)
                for q in (s.x[i][ix].long().masked_fill(~real, pad), s.x[w][ix].long().masked_fill(~real, -1), real)
            ]
        return out, int(s.n[ids, 2].max())


def order(
    T, rng
):  # similar lengths together, BUDGET teacher tokens a batch; yap's sentences are a tenth of the passages
    ny = T.yap
    other = np.arange(ny, len(T.n))
    while True:
        p = rng.permutation(other)
        for q in np.array_split(p, max(1, len(p) // 400_000)):
            q = np.concatenate((q, rng.integers(0, ny, int(len(q) * YAP / (1 - YAP)))))
            q = q[np.argsort(T.n[q, 0] + rng.random(len(q)))]
            blocks = []
            i = len(q)
            while i > 0:
                k = min(i, max(1, BUDGET // (-(-T.n[q[i - 1], 0] // 8) * 8)))
                blocks.append(q[i - k : i])
                i -= k
            rng.shuffle(blocks)
            yield from blocks


def pool(h, w, words):
    m = w >= 0
    b = torch.arange(len(w), device=w.device)[:, None] * words + w
    a = h.new_zeros(len(w) * words, h.size(-1)).index_add_(0, b[m], h[m])
    c = h.new_zeros(len(w) * words, 1).index_add_(0, b[m], h.new_ones(int(m.sum()), 1))
    return a / c.clamp_min(1), c[:, 0] > 0


ln = lambda h: F.layer_norm(h.float(), h.shape[-1:])


class Student(nn.Module):
    def __init__(s):
        super().__init__()
        s.config = BertConfig(
            vocab_size=VOCAB,
            hidden_size=D,
            num_hidden_layers=3,
            num_attention_heads=4,
            intermediate_size=4 * D,
            max_position_embeddings=256,
            hidden_dropout_prob=0.0,
            attention_probs_dropout_prob=0.0,
        )
        s.bert = BertModel(s.config, add_pooling_layer=False)
        s.bert.embeddings.word_embeddings.weight.requires_grad_(False)
        s.A, s.B = nn.Parameter(torch.randn(VOCAB, RANK) * 0.02), nn.Parameter(torch.randn(RANK, D) / RANK**0.5)
        s.out = nn.Linear(2 * D, 2048)

    def features(s, ids, real):
        h = s.bert(
            inputs_embeds=F.embedding(ids, s.A) @ s.B, attention_mask=real.long(), output_hidden_states=True
        ).hidden_states
        return torch.cat([ln(h[k]) for k in (2, 3)], -1)


T = Text(keep)
T.yap = len(np.load(R / "text/packed/yap.npz")["n"])
rng = np.random.default_rng(0)
held = np.concatenate((rng.choice(T.yap, 1500, False), T.yap + rng.choice(len(T.n) - T.yap, 1500, False)))
print(len(T.n), "passages", T.n.sum(0), flush=True)
big = (
    AutoModel.from_pretrained("BAAI/bge-m3", dtype=torch.bfloat16, attn_implementation="sdpa")
    .cuda()
    .eval()
    .requires_grad_(False)
)
big.encoder.layer = big.encoder.layer[:18]


@torch.no_grad()
def teach(ids, real):  # layers 12 and 18 of 24, before any final norm (XLM-R has none)
    h = big(input_ids=ids, attention_mask=real.long(), output_hidden_states=True).hidden_states
    return torch.cat([ln(h[k]) for k in (12, 18)], -1)


MASK = [l.rstrip("\n") for l in open(R / "bert/vocab.txt")].index("[MASK]")
net = Student().cuda()
stat = []
for j in range(0, 3000, 100):
    (ti, tw, tr, *_), w = T.get(held[j : j + 100])
    y, m = pool(teach(ti, tr), tw, w)
    stat.append(y[m])
stat = torch.cat(stat)
mean, sd = stat.mean(0), stat.std(0)
del stat


def pair(ids, hide):
    (ti, tw, tr, si, sw, sr), w = T.get(ids)
    y, a = pool(teach(ti, tr), tw, w)
    if hide:
        h = (torch.rand(len(ids), w, device="cuda") < 0.17) & (torch.rand(len(ids), 1, device="cuda") < 0.2)
        si = si.masked_fill(h.gather(1, sw.clamp_min(0)) & (sw >= 0), MASK)
    with torch.autocast("cuda", torch.bfloat16):
        x = net.features(si, sr)
    x, b = pool(x, sw, w)
    m = a & b
    return net.out(x[m]), (y[m] - mean) / sd


def test():
    r = []
    with torch.no_grad():
        for part in (held[:1500], held[1500:]):
            e = v = 0
            for j in range(0, 1500, 100):
                x, y = pair(part[j : j + 100], False)
                e, v = e + (x - y).square().sum((0)), v + y.square().sum(0)
            r += [round((1 - e[k].sum() / v[k].sum()).item(), 4) for k in (slice(0, 1024), slice(1024, 2048))]
    return r


params = [p for p in net.parameters() if p.requires_grad]
count = sum(p.numel() for n, p in net.named_parameters() if p.requires_grad and not n.startswith("out"))
print("student", count, flush=True)
decay = [p for p in params if p.ndim > 1 and p is not net.A]
opt = torch.optim.AdamW(
    [
        dict(params=decay, weight_decay=0.01),
        dict(params=[p for p in params if not any(p is q for q in decay)], weight_decay=0),
    ],
    lr=1e-3,
    betas=(0.9, 0.98),
    fused=True,
)
import copy

ema = copy.deepcopy(net).requires_grad_(False)
live = net
held_set = np.zeros(len(T.n), bool)
held_set[held] = True
it = order(T, rng)
t = time.time()
acc = words = 0


def save():
    s = ema
    b = copy.deepcopy(s.bert).cpu()
    b.embeddings.word_embeddings.weight.data = (s.A @ s.B).float().cpu()
    b.save_pretrained(R / ("bert-smoke" if smoke else "bert"), safe_serialization=True)
    torch.save(
        dict(A=s.A.data.cpu(), B=s.B.data.cpu(), out=s.out.state_dict(), mean=mean.cpu(), sd=sd.cpu()),
        R / ("bert-smoke" if smoke else "bert") / "factors.pt",
    )


for i in range(1, STEPS + 1):
    ids = next(it)
    ids = ids[~held_set[ids]]
    for g in opt.param_groups:
        g["lr"] = 1e-3 * min(1, i / 200) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * i / STEPS)))
    x, y = pair(ids, True)
    l = F.mse_loss(x, y)
    opt.zero_grad()
    l.backward()
    nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    opt.step()
    acc += l.detach()
    words += len(x)
    with torch.no_grad():
        torch._foreach_lerp_(
            [e for e, p in zip(ema.parameters(), net.parameters()) if p.requires_grad],
            params,
            max(0.0005, 10 / (i + 9)),
        )
    e = 100 if smoke else 2000
    if i % e == 0:
        net = ema
        r = test()
        net = live
        print(
            json.dumps(
                dict(
                    step=i,
                    seconds=round(time.time() - t),
                    mwords=round(words / 1e6, 1),
                    loss=round((acc / e).item(), 4),
                    yap_web_R2=r,
                )
            ),
            flush=True,
        )
        acc = 0
        save()
save()
print("done", flush=True)
