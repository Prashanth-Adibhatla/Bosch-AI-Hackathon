"""DeepLog-style LSTM for BGL: learns which log template usually comes next, scores surprises.

    python -m logpulse.detect.deeplog            # train, then write data/scores/lstm_bgl.parquet
    python -m logpulse.detect.deeplog --quick    # short check that everything runs
    python -m logpulse.detect.deeplog --score-only

No labels are used. The model trains on days 0-30; scores are put on a 0-1 scale using days 30-90.
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from logpulse.features import windows
from logpulse.features.scores import save_scores
from logpulse.parse.pipeline import PROCESSED, ROOT

PAD, UNK = 0, 1
TRAIN_DAYS, CALIBRATE_DAYS = 30, 90
REPEAT_S = 60            # the same template in the same group within 60 s counts once
MAX_SURPRISE = 20.0      # given to templates never seen in training ...
NEW_FOR = 10             # ... for their first 10 appearances; after that they are skipped, as the model cannot judge them
TOP_K = 9                # DeepLog's "expected next templates"
MODEL = ROOT / "models" / "lstm_bgl.pt"


@dataclass
class Sequences:
    tokens: np.ndarray   # every group's events in time order, each group preceded by `history` PADs
    target: np.ndarray   # position in `tokens` of each event
    day: np.ndarray      # per event: days since the start of the data
    w: np.ndarray        # per event: window index
    g: np.ndarray        # per event: group index
    prior: np.ndarray    # per event: earlier appearances of its template, system-wide


def drop_repeats(ev: pd.DataFrame, seconds: int = REPEAT_S) -> pd.DataFrame:
    """Storms repeat one line thousands of times; without this the model mostly learns storms."""
    gap = ev.groupby(["node_group", "template_id"], observed=True, sort=False).ts.diff()
    return ev[~(gap <= pd.Timedelta(seconds=seconds))]


def prepare(events: pd.DataFrame, history: int, minutes: int = 5, vocab: dict | None = None):
    """`events` must be in time order. Returns sequences, vocabulary, window start and group names."""
    ev = events.loc[~events.is_continuation, ["ts", "node_group", "template_id"]]
    start = ev.ts.min().floor(f"{minutes}min")        # same grid as features/windows.py
    ev = drop_repeats(ev)
    g, groups = pd.factorize(ev.node_group.astype(str), sort=True)
    names = ev.template_id.astype(str).to_numpy()
    day = ((ev.ts - start) / pd.Timedelta(days=1)).to_numpy()
    w = ((ev.ts - start) // pd.Timedelta(minutes=minutes)).to_numpy().astype(np.int64)
    if vocab is None:
        vocab = {t: i for i, t in enumerate(pd.unique(names[day < TRAIN_DAYS]), start=2)}
    ids = pd.Series(names).map(vocab).fillna(UNK).to_numpy().astype(np.int64)
    prior = pd.Series(names).groupby(names).cumcount().to_numpy()
    order = np.argsort(g, kind="stable")              # keeps time order inside each group
    target = np.arange(len(order)) + (g[order] + 1) * history
    tokens = np.full(len(order) + len(groups) * history, PAD, dtype=np.int64)
    tokens[target] = ids[order]
    return Sequences(tokens, target, day[order], w[order], g[order], prior[order]), vocab, start, list(groups)


def window_scores(surprise: np.ndarray, miss: np.ndarray, seq: Sequences) -> pd.DataFrame:
    """Per window and group: mean of the (up to) three largest surprises, and the number of top-k misses."""
    df = pd.DataFrame({"w": seq.w, "g": seq.g, "raw": surprise, "miss": miss, "day": seq.day})
    key = ["w", "g"]
    top = df.sort_values("raw", ascending=False, kind="stable").groupby(key, sort=False).head(3)
    out = top.groupby(key).raw.mean().to_frame()
    out["topk_misses"] = df.groupby(key).miss.sum()
    out["events"] = df.groupby(key).size()
    out["day"] = df.groupby(key).day.min()
    return out.reset_index()


def to_unit(raw: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Share of reference windows that were at most this surprising."""
    return np.searchsorted(np.sort(reference), raw, side="right") / max(len(reference), 1)


def network(n_tokens: int, emb: int, hidden: int, layers: int):
    from torch import nn

    class DeepLog(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(n_tokens, emb, padding_idx=PAD)
            self.lstm = nn.LSTM(emb, hidden, layers, batch_first=True, dropout=0.1 if layers > 1 else 0.0)
            self.out = nn.Linear(hidden, n_tokens)

        def forward(self, x):
            return self.out(self.lstm(self.emb(x))[0][:, -1])

    return DeepLog()


def pick_device(name: str | None) -> str:
    import torch
    if name:
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def train(seq: Sequences, vocab: dict, args, device: str) -> None:
    import torch
    from torch.nn import functional as F

    torch.manual_seed(args.seed)
    tokens = torch.as_tensor(seq.tokens, device=device)
    cut = TRAIN_DAYS * 0.9                            # validation is the last 10% of days, not random rows
    fit = torch.as_tensor(seq.target[seq.day < cut], device=device)
    val = torch.as_tensor(seq.target[(seq.day >= cut) & (seq.day < TRAIN_DAYS)], device=device)
    if args.quick:
        fit, val = fit[:5_000], val[:1_000]
    back = torch.arange(-args.history, 0, device=device)
    shape = dict(n_tokens=len(vocab) + 2, emb=args.emb, hidden=args.hidden, layers=args.layers)
    model = network(**shape).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"device {device} | {len(fit):,} training events | {len(val):,} validation events | {len(vocab)} templates")

    best, bad = float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        total = torch.zeros((), device=device)
        for idx in fit[torch.randperm(len(fit), device=device)].split(args.batch):
            x = tokens[idx[:, None] + back]
            x = torch.where((torch.rand(x.shape, device=device) < 0.01) & (x != PAD), UNK, x)  # so UNK has a meaning later
            loss = F.cross_entropy(model(x), tokens[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.detach() * len(idx)
        model.eval()
        with torch.no_grad():
            v = sum(F.cross_entropy(model(tokens[i[:, None] + back]), tokens[i], reduction="sum").item()
                    for i in val.split(args.batch)) / len(val)
        print(f"epoch {epoch:2d}  train loss {total.item() / len(fit):.4f}  validation loss {v:.4f}  {time.time() - t0:.0f}s", flush=True)
        if v < best - 1e-4:
            best, bad = v, 0
            args.model.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state": {k: t.cpu() for k, t in model.state_dict().items()}, "shape": shape,
                        "history": args.history, "vocab": vocab, "val_loss": v}, args.model)
        else:
            bad += 1
            if bad >= args.patience:
                print("validation loss stopped improving")
                break
    print(f"best validation loss {best:.4f}, saved to {args.model}")


def surprises(seq: Sequences, ckpt: dict, device: str, batch: int) -> tuple[np.ndarray, np.ndarray]:
    """-log p of each event given the events before it, and whether it was outside the top k."""
    import torch

    model = network(**ckpt["shape"]).to(device)
    model.load_state_dict(ckpt["state"])
    model.eval()
    tokens = torch.as_tensor(seq.tokens, device=device)
    back = torch.arange(-ckpt["history"], 0, device=device)
    s, m = [], []
    with torch.no_grad():
        for idx in torch.as_tensor(seq.target, device=device).split(batch):
            y = tokens[idx]
            logp = torch.log_softmax(model(tokens[idx[:, None] + back]), dim=1)
            own = logp.gather(1, y[:, None])
            unseen = y == UNK
            s.append(torch.where(unseen, MAX_SURPRISE, (-own[:, 0]).clamp(max=MAX_SURPRISE)).cpu().numpy())
            m.append((((logp > own).sum(1) >= TOP_K) | unseen).cpu().numpy())
    s, m = np.concatenate(s), np.concatenate(m)
    skip = (seq.tokens[seq.target] == UNK) & (seq.prior >= NEW_FOR)
    return np.where(skip, 0.0, s), m & ~skip


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="one epoch on a small slice; writes separate *_quick files")
    ap.add_argument("--score-only", action="store_true", help="use the saved model, do not train")
    ap.add_argument("--device", help="cuda, mps or cpu (default: the best available)")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--history", type=int, default=10)
    ap.add_argument("--emb", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", type=Path, default=MODEL)
    args = ap.parse_args()
    if args.quick:
        args.epochs, args.model = 1, args.model.with_stem(args.model.stem + "_quick")

    import torch
    device = pick_device(args.device)
    events = pd.read_parquet(PROCESSED / "bgl_events.parquet", columns=windows.COLUMNS)
    if not args.score_only:
        seq, vocab, _, _ = prepare(events, args.history)
        train(seq, vocab, args, device)

    ckpt = torch.load(args.model, map_location="cpu", weights_only=True)
    seq, _, start, groups = prepare(events, ckpt["history"], vocab=ckpt["vocab"])
    print(f"scoring {len(seq.target):,} events")
    df = window_scores(*surprises(seq, ckpt, device, 4096), seq)
    df = df[df.day >= TRAIN_DAYS]
    df["score"] = to_unit(df.raw.to_numpy(), df.raw[df.day < CALIBRATE_DAYS].to_numpy())
    df["window_start"] = start + pd.to_timedelta(df.w * 5, unit="min")
    df["node_group"] = np.array(groups)[df.g]
    path = save_scores(df, "lstm_quick" if args.quick else "lstm", extra=["raw", "topk_misses", "events"])
    print(f"{len(df):,} window scores written to {path}")


if __name__ == "__main__":
    main()
