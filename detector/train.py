"""Train the detector on the COO training split. Resumes from data/detector/last.pt if it exists.

    python detector/train.py                 # about 3 hours on an M3 Pro

Every second epoch the averaged weights are scored on a third of the validation pages, and the best are kept.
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
from predict import detect, score

OUT = DATA / "detector"


def seed_worker(_):
    seed = torch.initial_seed() % 2 ** 32
    random.seed(seed)
    np.random.seed(seed)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--steps", type=int, help="stop after this many steps, for a quick look; saves nothing")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    torch.manual_seed(0)
    dev = device()

    crops = Crops("train")
    val = Pages("val")
    val.pages = val.pages[::3]
    steps = len(crops) // args.batch
    total, warmup = args.epochs * steps, 500
    model = DBNet().to(dev)
    average = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999), use_buffers=True)
    optimizer = torch.optim.AdamW(model.parameters(), args.lr, weight_decay=1e-4)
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

    for epoch in range(first, args.epochs):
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
        if epoch % 2 == 1 or epoch + 1 == args.epochs or args.steps:
            result = score(val, detect(average.module.eval(), val, dev, min_score=0.5))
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
