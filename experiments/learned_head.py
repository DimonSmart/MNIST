"""Independent, gradient-free evolution of a fixed-sparsity linear classifier.

Learned feature extraction happens elsewhere. Only the readout is evolved.
"""
import csv
import json
from pathlib import Path
import numpy as np


def metrics(logits, labels):
    logits = logits.astype(np.float64, copy=False)
    maximum = logits.max(axis=-1, keepdims=True)
    loss = np.log(np.exp(logits - maximum).sum(axis=-1)) + maximum[:, 0] - logits[np.arange(len(labels)), labels]
    pred = logits.argmax(axis=-1)
    cm = np.bincount(labels * 10 + pred, minlength=100).reshape(10, 10)
    tp = np.diag(cm).astype(float)
    prec = np.divide(tp, cm.sum(axis=0), out=np.zeros(10), where=cm.sum(axis=0) != 0)
    rec = np.divide(tp, cm.sum(axis=1), out=np.zeros(10), where=cm.sum(axis=1) != 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(10), where=prec + rec != 0)
    return dict(accuracy=float(tp.sum()/len(labels)), precision=float(prec.mean()),
                recall=float(rec.mean()), f1=float(f1.mean()), loss=float(loss.mean()),
                samples=int(len(labels)), confusion=cm.tolist())


def evaluate_population(x, y, w, bias):
    # All individuals evaluated on the same batch, via one optimized GEMM.
    p, d, c = w.shape
    logits = (x @ w.transpose(1, 0, 2).reshape(d, p*c)).reshape(len(x), p, c)
    logits += bias[None, :, :]
    m = logits.max(axis=2)
    ce = np.log(np.exp(logits - m[:, :, None]).sum(axis=2)) + m
    ce -= logits[np.arange(len(x)), :, y]
    return ce.mean(axis=0, dtype=np.float64)


def initialize(rng, population, dim, fanin):
    masks = np.zeros((population, dim, 10), dtype=bool)
    weights = np.zeros(masks.shape, dtype=np.float32)
    for p in range(population):
        for c in range(10):
            ids = rng.choice(dim, fanin, replace=False)
            masks[p, ids, c] = True
            weights[p, ids, c] = rng.normal(0, .35, len(ids))
    return weights, masks, np.zeros((population, 10), dtype=np.float32)


def evolve(x, y, vx, vy, fanin, seed=98765, generations=6000, population=64,
           batch=512, validate_every=25, out=None, resume=False):
    """Fixed fan-in readout, random start. No learned head weights or gradients.
    Parent tournament is 2 candidates from top half; elite and global champion
    copies, immigrants, and signed perturbation plus optional rewiring.
    All candidates use exactly 10*fanin active edges and 10 output biases.
    Validation chooses minimum CE only; test not accessible here.
    """
    assert x.shape[1] >= fanin > 0 and population >= 20
    rng = np.random.default_rng(seed)
    d = x.shape[1]
    w, mask, b = initialize(rng, population, d, fanin)
    best_w = best_b = best_mask = None
    best_loss = float("inf")
    history = []
    objective = None
    start_generation = 1
    config = dict(seed=seed, generations=generations, population=population, dim=d,
                  fanin=fanin, batch=batch, validate_every=validate_every)
    checkpoint = Path(out)/"population.npz" if out is not None else None
    if resume and checkpoint is not None and checkpoint.exists():
        with np.load(checkpoint, allow_pickle=False) as state:
            if json.loads(state["config"].item()) != config:
                raise ValueError("Readout checkpoint config does not match")
            w, mask, b = state["weights"], state["mask"], state["bias"]
            best_w, best_mask, best_b = state["best_w"], state["best_mask"], state["best_bias"]
            history = [tuple(row) for row in state["history"]]
            best_loss = float(history[-1][3])
            rng.bit_generator.state = json.loads(state["rng_state"].item())
            start_generation = int(state["generation"]) + 1
    for g in range(start_generation, generations + 1):
        ids = rng.choice(len(x), min(batch, len(x)), replace=False)
        objective = evaluate_population(x[ids], y[ids], w, b)
        order = np.argsort(objective, kind="stable")
        # Score the top candidates on all validation examples; never touch test.
        if g == 1 or g % validate_every == 0 or g == generations:
            for j in order[:3]:
                vm = metrics(vx @ w[j] + b[j], vy)
                if vm["loss"] < best_loss:
                    best_loss = vm["loss"]
                    best_w, best_b, best_mask = w[j].copy(), b[j].copy(), mask[j].copy()
            current = metrics(vx @ best_w + best_b, vy)
            row = (g, current["accuracy"], current["f1"], current["loss"], float(objective[order[0]]), int(best_mask.sum()))
            history.append(row)
        if g != generations:
            nw = np.empty_like(w)
            nm = np.empty_like(mask)
            nb = np.empty_like(b)
            elite = max(1, population // 10)
            nw[:elite], nm[:elite], nb[:elite] = w[order[:elite]], mask[order[:elite]], b[order[:elite]]
            nw[elite], nm[elite], nb[elite] = best_w, best_mask, best_b
            immigrants = max(1, population // 20)
            step = .035 + .12 * (1 - (g-1)/generations)**.5
            for i in range(elite + 1, population - immigrants):
                parent = order[min(rng.integers(population // 2, size=2))]
                nw[i], nm[i], nb[i] = w[parent], mask[parent], b[parent]
                scale = .28 if rng.random() < .1 else step
                for _ in range(max(1, fanin * 10 // 12)):
                    c = rng.integers(10)
                    if rng.random() < .18:
                        nb[i,c] += rng.uniform(-scale, scale)
                    else:
                        j = rng.choice(np.flatnonzero(nm[i,:,c]))
                        nw[i,j,c] += rng.uniform(-scale, scale)
                if fanin < d and rng.random() < .65:
                    c = rng.integers(10)
                    src = rng.choice(np.flatnonzero(nm[i,:,c]))
                    dst = rng.choice(np.flatnonzero(~nm[i,:,c]))
                    nw[i,dst,c] = rng.uniform(-.35, .35)
                    nw[i,src,c] = 0
                    nm[i,src,c], nm[i,dst,c] = False, True
                nw[i] = np.clip(nw[i], -12, 12)
                nb[i] = np.clip(nb[i], -12, 12)
            nw[-immigrants:], nm[-immigrants:], nb[-immigrants:] = initialize(rng, immigrants, d, fanin)
            w, mask, b = nw, nm, nb
        if out is not None and (g % 500 == 0 or g == generations):
            out = Path(out)
            out.mkdir(parents=True, exist_ok=True)
            with (out / "population.tmp").open("wb") as file:
                np.savez_compressed(file, generation=g, weights=w, mask=mask, bias=b,
                                    best_w=best_w, best_mask=best_mask, best_bias=best_b,
                                    history=np.asarray(history), rng_state=json.dumps(rng.bit_generator.state),
                                    config=json.dumps(config))
            (out / "population.tmp").replace(out / "population.npz")
            with (out / "curve.csv").open("w", newline="") as file:
                writer = csv.writer(file); writer.writerow(["generation", "validation_accuracy", "validation_f1", "validation_loss", "batch_loss", "connections"])
                writer.writerows(history)
            print(f"genetic head k={fanin}: gen={g} val_acc={history[-1][1]:.5f} val_loss={best_loss:.5f}", flush=True)
    assert np.all(best_mask.sum(axis=0) == fanin) and np.all(best_w[~best_mask] == 0)
    return best_w, best_b, best_mask, history


def self_test():
    rng = np.random.default_rng(42)
    labels = rng.integers(10, size=200)
    x = np.eye(10, dtype=np.float32)[labels]
    w, m, b = initialize(rng, 20, 10, 3)
    p = evaluate_population(x, labels, w, b)
    loop = [metrics(x @ weight + bias, labels)["loss"] for weight, bias in zip(w, b)]
    np.testing.assert_allclose(p, loop, atol=1e-6)
    r = evolve(x[:120], labels[:120], x[120:], labels[120:], fanin=3, seed=1, generations=80, population=20, batch=40, validate_every=4)
    r2 = evolve(x[:120], labels[:120], x[120:], labels[120:], fanin=3, seed=1, generations=80, population=20, batch=40, validate_every=4)
    np.testing.assert_array_equal(r[0], r2[0])
    assert np.all(r[2].sum(axis=0) == 3)
    assert r[3][-1][3] < r[3][0][3]
    assert metrics(np.eye(10)[labels]*10, labels)["accuracy"] == 1
    print("genetic head: vectorized CE, exact sparsity, determinism and synthetic improvement verified")


if __name__ == "__main__":
    self_test()
