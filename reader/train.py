"""Fine-tune manga-ocr on the COO training regions. Resumes from data/reader/last.pt if it exists.

    python reader/train.py

After each epoch it reads the validation regions, cropped from the true polygons, and keeps the best weights.
The test split is never read here.
"""

import argparse
import json
import math
import time

import torch
import torch.nn.functional as F
from model import DATA, PAD, Pages, Vocabulary, build, crop, device, read
from words import Words

OUT = DATA / "reader"


def accuracy(model, vocabulary, pages):
    crops, truth = [], []
    for page in pages.pages:
        if page.regions:
            image = pages.image(page)
            crops += [crop(image, r.polygon) for r in page.regions]
            truth += [r.text for r in page.regions]
    return 100 * sum(a == b for a, b in zip(read(model.eval(), vocabulary, crops), truth, strict=True)) / len(truth)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--steps", type=int, help="stop after this many steps, for a quick look; saves nothing")
    args = ap.parse_args()
    torch.manual_seed(0)
    dev, vocabulary, val = device(), Vocabulary(), Pages("val")
    model = build().to(dev)
    steps = Words(0).total // args.batch
    total, warmup = args.epochs * steps, 500
    # The image encoder already reads manga, so it moves at half the speed of the text decoder.
    optimizer = torch.optim.AdamW([{"params": model.encoder.parameters(), "lr": args.lr / 2},
                                   {"params": [p for n, p in model.named_parameters() if not n.startswith("encoder.")]}],
                                  args.lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda i: min(1, (i + 1) / warmup) * (0.01 + 0.99 * (1 + math.cos(math.pi * min(i / total, 1))) / 2))
    first, best, log = 0, 0.0, []
    if (OUT / "last.pt").exists() and not args.steps:
        state = torch.load(OUT / "last.pt", map_location=dev, weights_only=True)
        for name, thing in (("model", model), ("optimizer", optimizer), ("schedule", schedule)):
            thing.load_state_dict(state[name])
        first, best, log = state["epoch"], state["best"], state["log"]
        print(f"resuming after epoch {first}")
    elif not args.steps:
        log.append({"epoch": 0, "val_accuracy": accuracy(model, vocabulary, val)})
        print(json.dumps(log[0]), flush=True)

    for epoch in range(first, args.epochs):
        loader = torch.utils.data.DataLoader(Words(epoch), args.batch, num_workers=4, drop_last=True, prefetch_factor=4)
        model.train()
        start, running = time.time(), 0.0
        for step, (images, ids) in enumerate(loader, 1):
            ids = ids.to(dev)
            out = model(pixel_values=images.to(dev), decoder_input_ids=ids[:, :-1],
                        decoder_attention_mask=(ids[:, :-1] != PAD).long(), use_cache=False).logits
            value = F.cross_entropy(out.flatten(0, 1).float(), ids[:, 1:].flatten(), ignore_index=PAD, label_smoothing=0.1)
            optimizer.zero_grad()
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            running += value.detach()
            if step % 100 == 0:
                mean, running = running.item() / 100, 0.0
                if not math.isfinite(mean):
                    raise SystemExit("error: the loss is no longer a number")
                print(f"epoch {epoch + 1} step {step}/{steps} loss {mean:.3f} {(time.time() - start) / step * 1000:.0f} ms per step", flush=True)
            if step == args.steps:
                break
        entry = {"epoch": epoch + 1, "minutes": (time.time() - start) / 60, "val_accuracy": accuracy(model, vocabulary, val)}
        log.append(entry)
        print(json.dumps(entry), flush=True)
        if args.steps:
            return
        if entry["val_accuracy"] > best:
            best = entry["val_accuracy"]
            torch.save(model.state_dict(), OUT / "best.pt")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict(),
                    "epoch": epoch + 1, "best": best, "log": log}, OUT / "last.tmp")
        (OUT / "last.tmp").replace(OUT / "last.pt")
        (OUT / "log.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
