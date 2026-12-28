"""Train the detector on synthetic pages; pick the checkpoint on real development pages.

python -m detector.train
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from . import CLASSES
from .data import MEAN, STD, Synthetic, collate, one_thread
from .evaluate import REAL_CLASSES, real_pages, synthetic_pages, torch_forward
from .metrics import summarize
from .model import Detector


def loss_of(outputs, heat, size, offset, mask) -> torch.Tensor:
    """CenterNet's penalty-reduced focal loss, plus L1 on size and offset at centres."""
    logits, pred_size, pred_offset = outputs
    p = logits.sigmoid()
    centre = (heat == 1).float()
    hit = F.logsigmoid(logits) * (1 - p) ** 2 * centre
    miss = F.logsigmoid(-logits) * p**2 * (1 - heat) ** 4 * (1 - centre)
    n = mask.sum().clamp(min=1)
    focal = -(hit.sum() + miss.sum()) / n
    l1_size = ((pred_size - size).abs() * mask[:, None]).sum() / n
    l1_offset = ((pred_offset - offset).abs() * mask[:, None]).sum() / n
    return focal + l1_size + l1_offset


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--init", type=Path, help="fine-tune from these weights")
    ap.add_argument("--first-seed", type=int, default=0, help="draw pages from this seed on")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--per-epoch", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", type=Path, default=Path("runs/detector"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = Detector().to(device)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=device, weights_only=True))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02)
    steps = args.epochs * (args.per_epoch // args.batch_size)
    warmup = 300
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (
            min(1, (s + 1) / warmup)
            * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
        ),
    )
    mean = torch.tensor(MEAN, device=device)[None, :, None, None]
    std = torch.tensor(STD, device=device)[None, :, None, None]
    history, best, first = [], -1.0, 0
    resume = args.out / "resume.pth"
    if resume.exists():  # pick up after a flat battery or a closed lid
        saved = torch.load(resume, map_location=device, weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        history, best, first = saved["history"], saved["best"], saved["epoch"]
        print(f"Resuming after epoch {first}", flush=True)
    started = time.time() - (history[-1]["minutes"] * 60 if history else 0)
    for epoch in range(first, args.epochs):
        loader = DataLoader(
            Synthetic(args.per_epoch, args.first_seed + epoch * args.per_epoch, augment=True),
            batch_size=args.batch_size,
            num_workers=args.workers,
            worker_init_fn=one_thread,
            collate_fn=collate,
            drop_last=True,
        )
        model.train()
        total = 0.0
        for batch in loader:
            x, *goal = (torch.from_numpy(a).to(device) for a in batch)
            x = (x.float() / 255 - mean) / std
            optimizer.zero_grad(set_to_none=True)
            loss = loss_of(model(x), *goal)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10)
            optimizer.step()
            schedule.step()
            total += loss.item()
        row = {"epoch": epoch + 1, "loss": total / len(loader)}
        if epoch % 3 == 2 or epoch == args.epochs - 1:
            forward = torch_forward(model.eval(), device)
            synth = summarize(synthetic_pages(forward, 200), CLASSES, 0.3)
            real = summarize(real_pages(forward, "dev"), REAL_CLASSES, 0.3)
            row |= {
                "synthetic_map50": synth["map50"],
                "real_dev_map50": real["map50"],
                "real_dev_ap": {k: v["ap50"] for k, v in real["per_class"].items()},
            }
            torch.save(model.state_dict(), args.out / "last.pth")
            if real["map50"] > best:
                best = real["map50"]
                torch.save(model.state_dict(), args.out / "model.pth")
        row["minutes"] = round((time.time() - started) / 60, 1)
        history.append(row)
        (args.out / "history.json").write_text(json.dumps(history, indent=1))
        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "schedule": schedule.state_dict(),
            "history": history,
            "best": best,
            "epoch": epoch + 1,
        }
        torch.save(state, resume.with_suffix(".tmp"))
        resume.with_suffix(".tmp").replace(resume)
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
