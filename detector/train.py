"""Train a detector on the COO training split. Resumes from data/detector/<name>/last.pt if it exists.

    python detector/train.py small           # about 3 hours on an M3 Pro
    python detector/train.py medium          # about 4 more: ResNet-34, grown from `small`, on enlarged pages

Every second or third epoch the averaged weights are scored on a third of the validation pages, and the best are kept.
The test split is never read here.
"""

import argparse
import json
import math
import random
import time

import numpy as np
import torch

from data import DATA, Crops, Pages
from dbnet import DBNet, device, loss
from predict import RUNS, detect, score

# `medium` is one time-boxed attempt to do better. On validation, `small` missed mostly small regions and did better
# on enlarged pages, so `medium` trains on larger crops of the page. See STATUS.md.
PLANS = {
    "small": {"epochs": 20, "lr": 1e-3, "every": 2, "hours": None, "crops": {}},
    "medium": {"epochs": 18, "lr": 6e-4, "every": 3, "hours": 4.0, "crops": {"scales": (0.8, 2.4), "harder": True}},
}


def seed_worker(_):
    seed = torch.initial_seed() % 2 ** 32
    random.seed(seed)
    np.random.seed(seed)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", choices=PLANS)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--steps", type=int, help="stop after this many steps, for a quick look; saves nothing")
    args = ap.parse_args()
    plan, (depth, zoom) = PLANS[args.name], RUNS[args.name]
    OUT = DATA / "detector" / args.name
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    dev = device()

    crops = Crops("train", **plan["crops"])
    val = Pages("val")
    val.pages = val.pages[::3]
    steps = len(crops) // args.batch
    total, warmup = plan["epochs"] * steps, 500
    model = DBNet(depth=depth)
    if args.name != "small":
        model.grow_from(torch.load(DATA / "detector" / "small" / "best.pt", map_location="cpu", weights_only=True))
    model.to(dev)
    average = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999), use_buffers=True)
    optimizer = torch.optim.AdamW(model.parameters(), plan["lr"], weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda i: min(1, (i + 1) / warmup) * (0.01 + 0.99 * (1 + math.cos(math.pi * min(i / total, 1))) / 2))
    first, best, log = 0, 0.0, []
    if (OUT / "last.pt").exists() and not args.steps:
        state = torch.load(OUT / "last.pt", map_location=dev, weights_only=True)
        model.load_state_dict(state["model"])
        average.load_state_dict(state["average"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        first, best, log = state["epoch"], state["best"], state["log"]
        print(f"resuming after epoch {first}")

    for epoch in range(first, plan["epochs"]):
        if plan["hours"] and sum(e["minutes"] for e in log) / 60 >= plan["hours"]:
            print("time limit reached")
            break
        torch.manual_seed(epoch)  # a resumed run draws the same crops
        loader = torch.utils.data.DataLoader(crops, args.batch, shuffle=True, drop_last=True, num_workers=args.workers,
                                             worker_init_fn=seed_worker, prefetch_factor=4)
        model.train()
        start, running = time.time(), 0.0
        for step, (images, target) in enumerate(loader, 1):
            value = loss(*model(images.to(dev)), target.to(dev))
            optimizer.zero_grad()
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            schedule.step()
            average.update_parameters(model)
            running += value.detach()
            if step % 100 == 0:
                mean = running.item() / 100
                running = 0.0
                if not math.isfinite(mean):
                    raise SystemExit("error: the loss is no longer a number")
                print(f"epoch {epoch + 1} step {step}/{steps} loss {mean:.3f} {(time.time() - start) / step * 1000:.0f} ms per step", flush=True)
            if step == args.steps:
                break
        entry = {"epoch": epoch + 1, "minutes": (time.time() - start) / 60}
        if (epoch + 1) % plan["every"] == 0 or epoch + 1 == plan["epochs"] or args.steps:
            result = score(val, detect(average.module.eval(), val, dev, zoom, min_score=0.5))
            entry["val_third"] = {k: result[k] for k in "PRH"}
            if result["H"] > best and not args.steps:
                best = result["H"]
                torch.save(average.module.state_dict(), OUT / "best.pt")
        log.append(entry)
        print(json.dumps(entry), flush=True)
        if args.steps:
            return
        torch.save({"model": model.state_dict(), "average": average.state_dict(), "optimizer": optimizer.state_dict(),
                    "schedule": schedule.state_dict(), "epoch": epoch + 1, "best": best, "log": log}, OUT / "last.tmp")
        (OUT / "last.tmp").replace(OUT / "last.pt")
        (OUT / "log.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
