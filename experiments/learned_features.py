#!/usr/bin/env python3
"""CPU MNIST: CNN reference and fixed learned-embedding readouts.

Unlike the sparse evolutionary core, the encoder is trained by backprop.
The genetic readout itself starts randomly and uses no gradients. All
variants are selected using train/validation only before official test.
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import time
import urllib.request

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from learned_head import evolve, metrics

ROOT = Path(__file__).resolve().parents[1]
TRAIN = (
    ("train-images.idx3-ubyte.gzip", "205fff3558bcb18026e1fd98e3ee17a94675ae873e7c6523dcc1c256a0e42ea8"),
    ("train-labels.idx1-ubyte.gzip", "023fd3d4a12cce252fdf1b809238f8db96cef6fcb576f138783be003bd386b7d"),
)
TEST = (
    ("t10k-images-idx3-ubyte.gz", "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6"),
    ("t10k-labels-idx1-ubyte.gz", "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6"),
)
MIRROR = "https://storage.googleapis.com/cvdf-datasets/mnist/"
TINY_ARCH = {"tiny5": ((6, 10, 12), 24), "tiny10": ((8, 16, 24), 24), "tiny20": ((12, 24, 32), 32)}


def load_idx(root, spec, download=False):
    blobs = []
    for name, sha in spec:
        path = root / name
        if not path.exists() and download:
            root.mkdir(parents=True, exist_ok=True)
            data = urllib.request.urlopen(MIRROR + name, timeout=120).read()
            if hashlib.sha256(data).hexdigest() != sha:
                raise ValueError(f"{name}: downloaded checksum mismatch")
            path.write_bytes(data)
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError(f"{name}: existing checksum mismatch")
        blobs.append(gzip.decompress(data))
    magic, n, h, w = struct.unpack(">4I", blobs[0][:16])
    lm, ln = struct.unpack(">2I", blobs[1][:8])
    if magic != 2051 or lm != 2049 or n != ln or (h, w) != (28, 28):
        raise ValueError("Unexpected IDX dimensions")
    x = np.frombuffer(blobs[0], dtype=np.uint8, offset=16).reshape(n, 1, h, w).copy()
    y = np.frombuffer(blobs[1], dtype=np.uint8, offset=8).astype(np.int64)
    assert len(y) == n and y.max() < 10
    return x, y


def split(y, train_count, val_count, seed):
    rng = np.random.default_rng(seed)
    hist = np.bincount(y, minlength=10)
    # Exact stratified counts, stable largest-remainder tie break.
    def allocate(total, available):
        ideal = total * available / available.sum()
        counts = np.floor(ideal).astype(int)
        order = np.argsort(-(ideal - counts), kind="stable")
        counts[order[:total-counts.sum()]] += 1
        return counts
    nv = allocate(val_count, hist)
    nt = allocate(train_count, hist - nv)
    tr, va = [], []
    for k in range(10):
        ids = rng.permutation(np.flatnonzero(y == k))
        va.extend(ids[:nv[k]])
        tr.extend(ids[nv[k]:nv[k]+nt[k]])
    tr = rng.permutation(tr).astype(np.int64)
    va = rng.permutation(va).astype(np.int64)
    assert len(tr) == train_count and len(va) == val_count
    assert np.intersect1d(tr, va).size == 0
    return tr, va


def tensor_pixels(x, resolution):
    value = torch.from_numpy(x).float().div_(255)
    if resolution == 14:
        value = F.avg_pool2d(value, 2)
    return value


class Encoder(nn.Module):
    def __init__(self, resolution, architecture):
        super().__init__()
        if architecture in TINY_ARCH:
            if resolution != 14:
                raise ValueError("Prespecified tiny architecture requires 14x14")
            (a, b, c), dimension = TINY_ARCH[architecture]
            self.conv = nn.Sequential(
                nn.Conv2d(1, a, 3, padding=1, bias=False), nn.BatchNorm2d(a), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(b, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(),
            )
        else:
            channels, dimension = ((24, 48, 64), 64) if architecture == "wide" else ((12, 24, 32), 32)
            a, b, c = channels
            self.conv = nn.Sequential(
                nn.Conv2d(1, a, 5, padding=2, bias=False), nn.BatchNorm2d(a), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(b, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(),
                nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(),
            )
        self.proj = nn.Sequential(nn.Flatten(), nn.Linear(c*(resolution//4)**2, dimension), nn.ReLU())
        self.dimension = dimension

    def forward(self, x):
        x = ((x - .1307) / .3081).contiguous(memory_format=torch.channels_last)
        return self.proj(self.conv(x))


class CNN(nn.Module):
    def __init__(self, resolution, architecture):
        super().__init__()
        self.encoder = Encoder(resolution, architecture)
        self.dropout = nn.Dropout(.20)
        self.head = nn.Linear(self.encoder.dimension, 10)

    def forward(self, x):
        return self.head(self.dropout(self.encoder(x)))


def augment(x):
    # Independent random affine transforms of training images only, with
    # bilinear interpolation and zero background. Never augment validation.
    n = len(x)
    theta = (torch.rand(n)*2-1) * (15*math.pi/180)
    scale = .9 + .2*torch.rand(n)
    co, si = torch.cos(theta)*scale, torch.sin(theta)*scale
    transform = torch.zeros(n, 2, 3)
    transform[:, 0, 0] = co
    transform[:, 1, 1] = co
    transform[:, 0, 1] = -si
    transform[:, 1, 0] = si
    transform[:, :, 2] = .14*(torch.rand(n, 2)*2-1)
    grid = F.affine_grid(transform, x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def predict(model, x, batch=256):
    model.eval()
    with torch.inference_mode():
        return torch.cat([model(x[i:i+batch]) for i in range(0, len(x), batch)]).numpy()


def save_torch(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def save_json(obj, path):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def write_csv(rows, path):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row))); writer.writeheader(); writer.writerows(rows)


def train_cnn(model, x, y, vx, vy, args, folder, split_hash, teacher=None, teacher_sha=None):
    model.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.0002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=.00008)
    history, best = [], (-1., float("-inf"))
    train_labels = torch.from_numpy(y)
    start_epoch = 0
    config = dict(seed=args.seed, resolution=args.resolution, architecture=args.architecture,
                  epochs=args.epochs, train_count=len(x), validation_count=len(vx), split=split_hash)
    if teacher is not None:
        config.update(distill_teacher_sha256=teacher_sha, distill_temperature=3.0, distill_alpha=.5)
    checkpoint = folder / "encoder-latest.pt"
    if args.resume and checkpoint.exists():
        state = torch.load(checkpoint, weights_only=False, map_location="cpu")
        if state["config"] != config:
            raise ValueError("Cannot resume CNN: config/split mismatch")
        model.load_state_dict(state["model"]); opt.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["scheduler"])
        history, best, start_epoch = state["history"], tuple(state["best"]), state["epoch"]
        torch.random.set_rng_state(state["torch_rng"])
    for epoch in range(start_epoch+1, args.epochs+1):
        model.train()
        order = torch.randperm(len(x))
        total_loss = 0.
        total_objective = 0.
        correct = 0
        start = time.perf_counter()
        for ids in order.split(args.batch):
            inp = augment(x[ids])
            target = train_labels[ids]
            opt.zero_grad(set_to_none=True)
            logits = model(inp)
            hard_loss = F.cross_entropy(logits, target)
            if teacher is not None:
                # The teacher's logits are evaluated only for augmented
                # training inputs. Teacher weights remain frozen throughout.
                with torch.no_grad():
                    teacher_logits = teacher(inp)
                temperature, alpha = 3.0, .5
                distill_loss = F.kl_div(F.log_softmax(logits/temperature, dim=1),
                                       F.softmax(teacher_logits/temperature, dim=1), reduction="batchmean")
                loss = (1-alpha)*hard_loss + alpha*temperature**2*distill_loss
            else:
                loss = hard_loss
            loss.backward()
            opt.step()
            total_loss += hard_loss.item()*len(ids)
            total_objective += loss.item()*len(ids)
            correct += (logits.detach().argmax(1)==target).sum().item()
        vm = metrics(predict(model, vx), vy)
        history.append(dict(epoch=epoch, train_accuracy=correct/len(x), train_loss=total_loss/len(x), train_objective=total_objective/len(x),
                            validation_accuracy=vm["accuracy"], validation_f1=vm["f1"], validation_loss=vm["loss"],
                            seconds=time.perf_counter()-start, learning_rate=opt.param_groups[0]["lr"]))
        score = (vm["accuracy"], -vm["loss"])
        if score > best:
            best = score
            save_torch(dict(model=model.state_dict(), epoch=epoch, validation=vm, config=config), folder/"encoder-best.pt")
        schedule.step()
        save_torch(dict(model=model.state_dict(), optimizer=opt.state_dict(), scheduler=schedule.state_dict(),
                        epoch=epoch, history=history, best=best, config=config, torch_rng=torch.random.get_rng_state()), checkpoint)
        write_csv(history, folder/"encoder-curve.csv")
        print(f"epoch={epoch} val_acc={vm['accuracy']:.5f} val_f1={vm['f1']:.5f} best={best[0]:.5f} seconds={history[-1]['seconds']:.2f}", flush=True)
    state = torch.load(folder/"encoder-best.pt", weights_only=False, map_location="cpu")
    model.load_state_dict(state["model"])
    model.eval()
    return state["epoch"], state["validation"], history


def count_macs(model, resolution):
    counts = []
    handles = []
    def hook(m, inp, out):
        if isinstance(m, nn.Conv2d):
            counts.append(out.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1])
        elif isinstance(m, nn.Linear):
            counts.append(out.numel() * m.in_features)
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            handles.append(m.register_forward_hook(hook))
    model.eval()
    with torch.inference_mode():
        model(torch.zeros(1, 1, resolution, resolution))
    for h in handles: h.remove()
    return int(sum(counts))


def train_sparse_gradient(x, y, vx, vy, original_w, original_b, fanin, seed, epochs):
    """Prune original gradient-trained head by per-output magnitude, then
    fine tune its fixed mask on standardized, cached train features.
    This is deliberately not evolution or a random start.
    """
    generator = torch.Generator().manual_seed(seed)
    tx, ty = torch.from_numpy(x), torch.from_numpy(y)
    mask = np.zeros_like(original_w, dtype=bool)
    # Magnitude in normalized feature coordinates.
    for c in range(10):
        mask[np.argsort(-np.abs(original_w[:,c]), kind="stable")[:fanin], c] = True
    mask_t = torch.from_numpy(mask)
    w = nn.Parameter(torch.from_numpy(original_w * mask))
    b = nn.Parameter(torch.from_numpy(original_b.copy()))
    opt = torch.optim.AdamW([w,b], lr=.01, weight_decay=.0001)
    best = (-1., float("-inf"))
    history=[]
    # Include the pruned, not-yet-finetuned initialization in validation selection.
    for epoch in range(epochs+1):
        if epoch:
            for ids in torch.randperm(len(x), generator=generator).split(256):
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(tx[ids] @ (w*mask_t) + b, ty[ids])
                loss.backward(); opt.step()
        with torch.no_grad():
            ww = (w*mask_t).detach().numpy().copy(); bb = b.detach().numpy().copy()
        vm = metrics(vx @ ww + bb, vy)
        history.append(dict(epoch=epoch, validation_accuracy=vm["accuracy"], validation_f1=vm["f1"], validation_loss=vm["loss"]))
        score = (vm["accuracy"], -vm["loss"])
        if score > best:
            best = score; bw, bbias = ww.copy(), bb.copy()
    assert np.all(bw[~mask] == 0) and np.all(mask.sum(axis=0)==fanin)
    return bw, bbias, mask, history


def head_metrics(raw_features, labels, weight, bias):
    return metrics(raw_features @ weight + bias, labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", type=int, choices=[14,28], default=28)
    parser.add_argument("--architecture", choices=["wide","compact",*TINY_ARCH], default="wide")
    parser.add_argument("--teacher", type=Path, help="frozen wide-14 encoder/head checkpoint for distillation")
    parser.add_argument("--seed", type=int, default=98765)
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--gen", type=int, default=8000)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--test-cache", type=Path, default=Path("runs/mnist-feature-test-data"))
    parser.add_argument("--smoke", action="store_true", help="real 2400/600 subset, no official test")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    folder = args.out.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/"encoder-latest.pt").exists() and not args.resume:
        raise ValueError("Use a fresh output directory or --resume")
    if args.smoke:
        args.epochs = 1; args.gen = 60
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    start = time.perf_counter()

    pixels, labels = load_idx(ROOT/"legacy/Mnist", TRAIN)
    train_ids, val_ids = split(labels, 2400 if args.smoke else 50000, 600 if args.smoke else 10000, args.seed)
    split_hash = hashlib.sha256(train_ids.astype("<i8").tobytes()+val_ids.astype("<i8").tobytes()).hexdigest()
    np.savez_compressed(folder/"split-indices.npz", train=train_ids, validation=val_ids)
    x, y = tensor_pixels(pixels[train_ids], args.resolution), labels[train_ids]
    vx, vy = tensor_pixels(pixels[val_ids], args.resolution), labels[val_ids]
    model = CNN(args.resolution, args.architecture)
    teacher=teacher_sha=teacher_info=None
    if args.teacher is not None:
        if args.resolution != 14 or args.architecture not in TINY_ARCH:
            raise ValueError("Distillation is prespecified for tiny 14x14 cases")
        checkpoint_path=args.teacher.resolve()
        teacher_sha=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
        state=torch.load(checkpoint_path, weights_only=False, map_location="cpu")
        teacher_cfg=state["config"]
        expected=dict(seed=args.seed, resolution=14, architecture="wide",
                      train_count=len(x), validation_count=len(vx), split=split_hash)
        for key,value in expected.items():
            if teacher_cfg.get(key)!=value:
                raise ValueError(f"Teacher differs from student training split/config: {key}")
        if not args.smoke and teacher_cfg.get("epochs")!=32:
            raise ValueError("Expected the prespecified frozen 32-epoch wide teacher")
        # Do not consume the student's random training stream while creating
        # and restoring teacher parameters.
        rng_state=torch.random.get_rng_state()
        teacher=CNN(14,"wide").to(memory_format=torch.channels_last)
        teacher.load_state_dict(state["model"])
        teacher.eval().requires_grad_(False)
        torch.random.set_rng_state(rng_state)
        teacher_info=dict(config=teacher_cfg, selected_epoch=state["epoch"], validation=state["validation"])
        print(f"Frozen teacher sha256={teacher_sha} validation={state['validation']['accuracy']:.5f}",flush=True)
    best_epoch, cnn_val, history = train_cnn(model,x,y,vx,vy,args,folder,split_hash,teacher,teacher_sha)
    del teacher
    # Feature encoder is frozen now. Reuse its embedding for every head.
    train_features, val_features = predict(model.encoder,x), predict(model.encoder,vx)
    mu = train_features.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = np.maximum(train_features.std(axis=0), .05).astype(np.float32)
    tx = np.ascontiguousarray((train_features-mu)/std)
    tv = np.ascontiguousarray((val_features-mu)/std)
    dense_w = model.head.weight.detach().numpy().T.copy()
    dense_b = model.head.bias.detach().numpy().copy()
    # Equivalent weights in normalized feature coordinates, for fair sparse
    # gradient control. Genetic readouts do not use these learned head weights.
    ow = dense_w*std[:,None]; ob = dense_b+mu@dense_w
    np.testing.assert_allclose(val_features@dense_w+dense_b,tv@ow+ob,atol=2e-4,rtol=2e-5)
    dimension=model.encoder.dimension
    encoder_params=sum(p.numel() for p in model.encoder.parameters())
    encoder_macs=count_macs(model.encoder,args.resolution)
    heads=[("cnn_dense",dense_w,dense_b,np.ones_like(dense_w,dtype=bool))]
    head_times={"cnn_dense":sum(r["seconds"] for r in history)}
    for k in (8,16):
        t=time.perf_counter()
        w,b,mask,h=train_sparse_gradient(tx,y,tv,vy,ow,ob,k,args.seed+1000+k,epochs=1 if args.smoke else 18)
        write_csv(h, folder/f"gradient-k{k}-curve.csv")
        # Fold standardization into readout, so inference has no separate
        # subtract/divide per feature; mask remains exact and unchanged.
        folded_w=w/std[:,None]; folded_b=b-mu@folded_w
        heads.append((f"gradient_pruned_k{k}",folded_w,folded_b,mask))
        head_times[f"gradient_pruned_k{k}"]=time.perf_counter()-t
        t=time.perf_counter()
        w,b,mask,h=evolve(tx,y,tv,vy,k,seed=args.seed+2000+k,generations=args.gen,
                          population=64,batch=512,validate_every=25 if not args.smoke else 5,
                          out=folder/f"genetic-k{k}", resume=args.resume)
        folded_w=w/std[:,None]; folded_b=b-mu@folded_w
        heads.append((f"genetic_random_k{k}",folded_w,folded_b,mask))
        head_times[f"genetic_random_k{k}"]=time.perf_counter()-t
    # Save all prespecified trained heads and their masks before test load.
    results=[]
    for name,w,b,mask in heads:
        assert np.all(w[~mask]==0)
        np.savez_compressed(folder/f"{name}.npz", weights=w, bias=b, mask=mask)
        links=int(mask.sum())
        val=head_metrics(val_features,vy,w,b)
        assert np.isfinite(val["loss"])
        row=dict(model=name, head_connections=links, head_biases=10,
                 encoder_trainable_params=encoder_params, total_trainable_params_used=encoder_params+links+10,
                 encoder_macs_per_image=encoder_macs, theoretical_total_macs_per_image=encoder_macs+links,
                 training_seconds=head_times[name], validation=val, official_test=None)
        results.append(row)
        print(f"validation {name}: acc={val['accuracy']:.5f} f1={val['f1']:.5f} head_links={links} total_params={row['total_trainable_params_used']}",flush=True)
    summary=dict(status="validation-only", seed=args.seed,resolution=args.resolution,architecture=args.architecture,
        training_mode="distill" if teacher_sha else "direct", teacher_sha256=teacher_sha, teacher=teacher_info,
        distill_temperature=3.0 if teacher_sha else None, distill_alpha=.5 if teacher_sha else None,
        dimension=dimension,train_count=len(x),validation_count=len(vx),split_sha256=split_hash,
        train_file_sha256=[sha for _,sha in TRAIN],best_cnn_epoch=best_epoch, cnn_validation=cnn_val,
        threads=args.threads, torch_version=torch.__version__,cnn_epochs=args.epochs,genetic_generations=args.gen,
        wall_seconds=time.perf_counter()-start,results=results)
    save_json(summary,folder/"summary.json")
    if not args.smoke:
        # Official test only now: no more training, pruning, or selection.
        test_x,test_y=load_idx(args.test_cache.resolve(),TEST,download=True)
        assert len(test_y)==10000
        test_features=predict(model.encoder,tensor_pixels(test_x,args.resolution))
        for row,(_,w,b,_) in zip(results,heads):
            row["official_test"]=head_metrics(test_features,test_y,w,b)
            print(f"OFFICIAL_TEST {row['model']} acc={row['official_test']['accuracy']:.5f} "
                  f"precision={row['official_test']['precision']:.5f} recall={row['official_test']['recall']:.5f} "
                  f"f1={row['official_test']['f1']:.5f} links={row['head_connections']} total_params={row['total_trainable_params_used']}",flush=True)
        summary["status"]="complete"; summary["test_file_sha256"]=[sha for _,sha in TEST]
        summary["wall_seconds"]=time.perf_counter()-start
        save_json(summary,folder/"summary.json")
    # Render transparent comparison chart from actual measured JSON.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names=[r["model"] for r in results]
    vals=[100*r["validation"]["accuracy"] for r in results]
    fig,ax=plt.subplots(figsize=(11,4.7),layout="constrained")
    idx=np.arange(len(names)); ax.bar(idx-.16,vals,.32,label="Validation",color="#2a9d8f")
    if not args.smoke:
        ax.bar(idx+.16,[100*r["official_test"]["accuracy"] for r in results],.32,label="Official test", color="#426e9c")
    ax.axhline(99,color="#a64253",ls="--",lw=1,label="99% target")
    ax.set_xticks(idx,[n.replace("_","\n") for n in names],fontsize=9)
    ax.set(ylabel="Accuracy (%)",ylim=(0,100),title=f"Fixed learned encoder: {args.resolution}×{args.resolution}, {args.architecture}, seed {args.seed}")
    ax.legend(frameon=False,loc="lower right"); fig.savefig(folder/"head-comparison.png",dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4),layout="constrained")
    ax.plot([r["epoch"] for r in history],[100*r["validation_accuracy"] for r in history],label="Validation",color="#2a9d8f",lw=2)
    ax.plot([r["epoch"] for r in history],[100*r["train_accuracy"] for r in history],label="Augmented train",color="#426e9c",lw=2)
    ax.axhline(99,color="#a64253",ls="--",lw=1,label="99% target")
    ax.set(xlabel="Epoch",ylabel="Accuracy (%)",title="CNN learning curve",ylim=(0,100)); ax.legend(frameon=False)
    fig.savefig(folder/"encoder-learning.png",dpi=180); plt.close(fig)
    print("FINAL_LEARNED_FEATURE_SUMMARY "+json.dumps(summary),flush=True)


if __name__=="__main__":
    main()
