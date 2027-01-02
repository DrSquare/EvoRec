"""Part 4, Section 6: is there a ceiling, and why is the output layer the bottleneck?

python examples/part4_scaling.py        (about 6 minutes; five model sizes are trained)
"""

from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

from _common import END_DAY, SMALL, TEST_DAY, epochs, heron, heron_split, save, section, table
from evorec.benchmark import heron_eligibility
from evorec.scaling import ceiling_interval, fit_power_law
from evorec.sequence import EventModel, sampled_softmax_loss
from evorec.serving import cluster_mean_ci, evaluate_at_cache_age


def output_layer_cost() -> str:
    n, d, batch = (20_000 if SMALL else 500_000), 256, 128
    rng = torch.Generator().manual_seed(0)
    target = torch.randint(n, (batch,), generator=rng)
    rows = []
    for name, dim, negatives in (
        ("full softmax", d, None),
        ("sampled softmax, 4,096 negatives", d, 4096),
        ("sampled softmax + projection to 64", 64, 4096),
    ):
        items = torch.randn(n, dim, generator=rng, requires_grad=True)
        h = torch.randn(batch, d, generator=rng, requires_grad=True)
        shrink = torch.randn(d, dim, generator=rng, requires_grad=True) if dim < d else None
        times = []
        for _ in range(4):
            start = time.perf_counter()
            x = h if shrink is None else h @ shrink
            if negatives is None:
                loss = F.cross_entropy(x @ items.T, target)
            else:
                # Only the sampled rows need a gradient, as with a sparse embedding table.
                neg = torch.randint(n, (negatives,), generator=rng)
                table_rows = torch.cat([target, neg])
                sub = items.detach()[table_rows].requires_grad_()
                logits = torch.cat([(x * sub[:batch]).sum(-1, keepdim=True), x @ sub[batch:].T], 1)
                loss = F.cross_entropy(logits, torch.zeros(batch, dtype=torch.long))
            loss.backward()
            times.append(time.perf_counter() - start)
            items.grad = None
        rows.append(
            {
                "output layer": name,
                "ms per batch": 1000 * float(np.median(times[1:])),
                "item table, MB": n * dim * 4 / 1e6,
            }
        )
    print(f"{n:,} titles, batch of {batch}, final vector of {d}, forward and backward pass:")
    return table(rows, 1)


def main() -> None:
    section("1. The output layer")
    cost = output_layer_cost()
    print(cost)
    # The estimate itself: sampled softmax approaches the full loss as negatives increase.
    g = torch.Generator().manual_seed(1)
    items, h = torch.randn(2000, 32, generator=g) * 0.3, torch.randn(256, 32, generator=g)
    y = torch.randint(2000, (256,), generator=g)
    exact = F.cross_entropy(h @ items.T, y).item()
    print(f"\nloss with the full softmax {exact:.3f}")
    for m in (50, 500, 5000):
        est = np.mean([sampled_softmax_loss(h, y, items, m, g).item() for _ in range(20)])
        print(f"loss with {m:>5,} sampled negatives {est:.3f}")

    section("2. Five sizes of the event model")
    log = heron()
    data, split = heron_split(log)
    eligible = heron_eligibility(log, END_DAY * 24)
    rows, size, quality, stderr = [], [], [], []
    for dim in (8, 16, 32, 64, 128):
        m = EventModel(dim=dim, epochs=epochs(20)).fit(split.train)
        r = evaluate_at_cache_age(m, data, TEST_DAY * 24, 0.0, eligible)
        mean, lo, hi = cluster_mean_ci(r["mrr"], r["user"])
        size.append(m.n_parameters())
        quality.append(mean)
        stderr.append((hi - lo) / 3.92)
        rows.append(
            {
                "width": dim,
                "parameters": size[-1],
                "MRR": mean,
                "95% interval": f"{lo:.3f} to {hi:.3f}",
            }
        )
        print(f"  width {dim}: {size[-1]:,} parameters, MRR {mean:.3f}", flush=True)
    text = table(rows)

    ceilings = []
    for name, k in (("smallest three sizes", 3), ("smallest four sizes", 4), ("all five sizes", 5)):
        law = fit_power_law(size[:k], quality[:k])
        lo, hi, share = ceiling_interval(size[:k], quality[:k], stderr[:k], 50 if SMALL else 500)
        ceilings.append(
            {
                "fitted on": name,
                "ceiling": f"{law.ceiling:.3f}" if law.identified else "not identified",
                "95% interval": f"{lo:.3f} to {hi:.3f}"
                if np.isfinite(hi)
                else f"{lo:.3f} to no limit",
                "draws with a finite ceiling": f"{share:.0%}",
            }
        )
    law_text = table(ceilings)
    print("\n" + text + "\n\n" + law_text)
    note = (
        "Until the curve has clearly bent, the data say little about the ceiling: the interval is"
        " wide, and some draws have no finite ceiling at all. The interval covers the noise in each"
        " MRR and not the choice of curve or the variation between training seeds."
    )
    print("\n" + note)
    save(
        "part4_scaling.md",
        "# Part 4: model size and the output layer\n\n" + "\n\n".join([text, law_text, note, cost]),
    )


if __name__ == "__main__":
    main()
