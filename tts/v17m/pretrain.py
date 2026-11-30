import json, math, random, time
import torch
import torch.nn.functional as F
from dataclasses import replace
from voca.train import start_tracking, atomic_save, export_model
from initialize import initialize
from model import RUN

STEPS = 14000
WIDTHS = (448, 256)

def crop(rows):
    texts, conds, styles, feats, masks = [], [], [], [], []
    for text, cond, style, feat in random.choices(rows,k=8):
        n = len(text)
        lo = random.randint(0,max(0,n-128))
        size = min(n,128)
        for a, dest in ((text,texts),(cond,conds),(feat,feats)):
            dest.append(F.pad(a[lo:lo+size],(0,0,0,128-size)))
        styles.append(style)
        pos = torch.arange(128)
        masks.append((pos >= (11 if lo else 0)) & (pos < size-(11 if lo+size<n or size<128 else 0)))
    return [torch.stack(a).cuda().float() for a in (texts,conds,styles,feats,masks)]


@torch.no_grad()
def evaluate(d, rows):
    numerator = denominator = absolute = count = 0.
    for text, cond, style, feat in rows:
        y = d.features(*[v[None].cuda().float() for v in (text,cond,style)])[0].T
        feat = feat.cuda().float()
        diff = y-feat
        numerator += diff.square().sum().item()
        denominator += feat.square().sum().item()
        absolute += diff.abs().sum().item()
        count += feat.numel()
    return dict(relative_l2=(numerator/denominator)**.5, mae=absolute/count)


def main():
    random.seed(43)
    torch.manual_seed(43)
    train, valid = torch.load(RUN.parent/'eng-decoder-v17n-narrow/targets.pt', weights_only=True)
    teacher, models = initialize(train, WIDTHS)
    for d in models.values():
        assert all(isinstance(layer.weight, torch.nn.Parameter) for layer in d.modules()
                   if isinstance(layer, torch.nn.Conv1d))
    head = teacher.decoder.generator.requires_grad_(False)
    opts = {w:torch.optim.AdamW([p for name,p in d.named_parameters() if not name.startswith('generator.')],
                                lr=.0003, fused=True) for w,d in models.items()}
    tracker = start_tracking('eng-decoder-v17m-trunk-r2', dict(steps=STEPS,widths=WIDTHS))
    start = time.monotonic()
    for step in range(1, STEPS+1):
        text,cond,style,target,mask = crop(train)
        record = {}
        for w,d in models.items():
            opt = opts[w]
            opt.param_groups[0]['lr'] = (.00003+.00027*(1+math.cos(math.pi*step/STEPS))/2)*min(1,step/100)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                y = d.features(text,cond,style)
                error = (y.float()-target.transpose(1,2))*mask[:,None]
                projected = head.condition(error)-head.condition.bias[None,:,None]
                gain = F.conv1d(error,head.source_gains.weight[:,:-1],padding=1)
                loss = error.square().mean()+.25*projected.float().square().mean()+gain.float().square().mean()
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(d.parameters(),5.)
            torch._assert_async(grad.isfinite(), 'non-finite regression gradient')
            opt.step()
            if step%100 == 0:
                record[f'{w}/loss'] = float(loss.detach())
            if step%1000 == 0:
                record.update({f'{w}/{k}':v for k,v in evaluate(d,valid).items()})
                teacher.decoder = d
                teacher.config = replace(teacher.config,style_generator='wavehax_nonorm',decoder_channels=w)
                folder = RUN/str(w)
                folder.mkdir(exist_ok=True)
                export_model(teacher,folder/'warm.pt',step)
        if record:
            record.update(step=step, seconds=time.monotonic()-start)
            print(json.dumps(record,allow_nan=False),flush=True)
            if tracker:
                tracker.log(record,step=step)
    if tracker:
        tracker.finish()

if __name__ == '__main__':
    main()
