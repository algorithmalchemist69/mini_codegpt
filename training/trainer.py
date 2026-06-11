"""
Training loop for MiniCodeGPT.

Follows the same structure as the MAE trainer:
  - Cosine LR schedule with linear warmup
  - Gradient clipping
  - Checkpoint save/resume
  - TensorBoard logging
  - Periodic text generation to monitor learning progress
"""

import math
import time
import csv
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter


# ── LR Schedule ──────────────────────────────────────────────────────────────

def get_lr(step: int, total_steps: int, warmup_steps: int,
           base_lr: float, min_lr: float) -> float:
    """Linear warmup then cosine decay to min_lr."""
    if step < warmup_steps:
        return base_lr * step / max(warmup_steps, 1)
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * progress))


# ── Utilities ─────────────────────────────────────────────────────────────────

class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = self.avg = self.sum = self.count = 0.0

    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


# ── Trainer ──────────────────────────────────────────────────────────────────

class Trainer:
    def __init__(self, model: nn.Module, train_loader: DataLoader,
                 val_loader: DataLoader, cfg: dict, device: torch.device,
                 tokenizer, output_dir: str = "checkpoints"):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = cfg
        self.device = device
        self.tokenizer = tokenizer
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        t = cfg['training']
        self.epochs = t['epochs']
        self.base_lr = float(t['base_lr'])
        self.min_lr = float(t['min_lr'])
        self.weight_decay = float(t['weight_decay'])
        self.grad_clip = float(t['grad_clip'])
        self.warmup_epochs = int(t['warmup_epochs'])
        self.log_every = cfg['logging']['log_every']
        self.save_every = cfg['logging']['save_every']
        self.generate_every = cfg['logging'].get('generate_every', 1)

        # Total steps for LR schedule
        self.steps_per_epoch = len(train_loader)
        self.total_steps = self.epochs * self.steps_per_epoch
        self.warmup_steps = self.warmup_epochs * self.steps_per_epoch

        # Build optimizer — no weight decay on biases/norms
        decay_params, no_decay_params = [], []
        for name, p in model.named_parameters():
            if p.requires_grad:
                if p.ndim >= 2:
                    decay_params.append(p)
                else:
                    no_decay_params.append(p)
        self.optimizer = torch.optim.AdamW(
            [{'params': decay_params, 'weight_decay': self.weight_decay},
             {'params': no_decay_params, 'weight_decay': 0.0}],
            lr=self.base_lr,
            betas=tuple(t['betas']),
        )

        self.start_epoch = 0
        self.global_step = 0

        # Logging
        if cfg['logging']['tensorboard']:
            tb_dir = self.output_dir / "tensorboard"
            self.writer = SummaryWriter(str(tb_dir))
        else:
            self.writer = None

        # CSV log
        self.csv_path = self.output_dir / "training_log.csv"
        if not self.csv_path.exists():
            with open(self.csv_path, 'w', newline='') as f:
                csv.writer(f).writerow(['epoch', 'train_loss', 'val_loss',
                                        'train_ppl', 'val_ppl', 'lr', 'time_s'])

    def _set_lr(self, lr: float):
        for g in self.optimizer.param_groups:
            g['lr'] = lr

    def _train_epoch(self, epoch: int) -> float:
        self.model.train()
        meter = AverageMeter()
        t0 = time.time()

        for batch_idx, (x, y) in enumerate(self.train_loader):
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)

            # Update LR
            lr = get_lr(self.global_step, self.total_steps,
                        self.warmup_steps, self.base_lr, self.min_lr)
            self._set_lr(lr)

            logits = self.model(x)                       # (B, T, V)
            B, T, V = logits.shape
            loss = torch.nn.functional.cross_entropy(
                logits.view(B * T, V), y.view(B * T)
            )

            self.optimizer.zero_grad()
            loss.backward()
            if self.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()

            meter.update(loss.item(), n=B)

            if self.writer:
                self.writer.add_scalar('train/loss', loss.item(), self.global_step)
                self.writer.add_scalar('train/lr', lr, self.global_step)

            if (batch_idx + 1) % self.log_every == 0:
                elapsed = time.time() - t0
                print(f"  Epoch {epoch+1} | step {batch_idx+1}/{self.steps_per_epoch} | "
                      f"loss={meter.avg:.4f} | ppl={math.exp(min(meter.avg, 20)):.1f} | "
                      f"lr={lr:.2e} | {elapsed:.0f}s")

            self.global_step += 1

        return meter.avg

    @torch.no_grad()
    def _val_epoch(self) -> float:
        self.model.eval()
        meter = AverageMeter()
        for x, y in self.val_loader:
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)
            logits = self.model(x)
            B, T, V = logits.shape
            loss = torch.nn.functional.cross_entropy(
                logits.view(B * T, V), y.view(B * T)
            )
            meter.update(loss.item(), n=x.size(0))
        return meter.avg

    @torch.no_grad()
    def _generate_sample(self, prompt: str = "def ") -> str:
        """Generate a short code snippet for qualitative monitoring."""
        self.model.eval()
        ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        idx = torch.tensor([ids], dtype=torch.long, device=self.device)
        out = self.model.generate(idx, max_new_tokens=128, temperature=0.8,
                                  top_k=40, top_p=0.95,
                                  eos_id=self.tokenizer.eos_id)
        return self.tokenizer.decode(out[0].tolist())

    def save_checkpoint(self, epoch: int, val_loss: float, tag: str = ""):
        fname = f"checkpoint_epoch{epoch+1}{tag}.pt"
        torch.save({
            'epoch': epoch,
            'global_step': self.global_step,
            'model_state': self.model.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'val_loss': val_loss,
        }, self.output_dir / fname)
        print(f"  Saved checkpoint: {fname}")

    def load_checkpoint(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt['model_state'])
        self.optimizer.load_state_dict(ckpt['optimizer_state'])
        self.start_epoch = ckpt['epoch'] + 1
        self.global_step = ckpt['global_step']
        print(f"Resumed from {path} (epoch {self.start_epoch})")

    def fit(self):
        best_val_loss = float('inf')
        print(f"\nTraining MiniCodeGPT for {self.epochs} epochs "
              f"({self.total_steps:,} steps total)\n")

        for epoch in range(self.start_epoch, self.epochs):
            t0 = time.time()
            train_loss = self._train_epoch(epoch)
            val_loss = self._val_epoch()
            epoch_time = time.time() - t0

            train_ppl = math.exp(min(train_loss, 20))
            val_ppl = math.exp(min(val_loss, 20))
            lr = get_lr(self.global_step, self.total_steps,
                        self.warmup_steps, self.base_lr, self.min_lr)

            print(f"\nEpoch {epoch+1}/{self.epochs} | "
                  f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                  f"train_ppl={train_ppl:.1f} | val_ppl={val_ppl:.1f} | "
                  f"time={epoch_time:.0f}s\n")

            if self.writer:
                self.writer.add_scalar('epoch/train_loss', train_loss, epoch)
                self.writer.add_scalar('epoch/val_loss', val_loss, epoch)
                self.writer.add_scalar('epoch/train_ppl', train_ppl, epoch)
                self.writer.add_scalar('epoch/val_ppl', val_ppl, epoch)

            with open(self.csv_path, 'a', newline='') as f:
                csv.writer(f).writerow([epoch + 1, f"{train_loss:.4f}",
                                        f"{val_loss:.4f}", f"{train_ppl:.1f}",
                                        f"{val_ppl:.1f}", f"{lr:.2e}",
                                        f"{epoch_time:.0f}"])

            if (epoch + 1) % self.save_every == 0:
                self.save_checkpoint(epoch, val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self.save_checkpoint(epoch, val_loss, tag="_best")

            if (epoch + 1) % self.generate_every == 0:
                sample = self._generate_sample("def ")
                print(f"--- Generated sample (epoch {epoch+1}) ---\n{sample}\n---\n")
                if self.writer:
                    self.writer.add_text('generation', sample, epoch)

        if self.writer:
            self.writer.close()
        print(f"\nTraining complete. Best val_loss: {best_val_loss:.4f} "
              f"(ppl={math.exp(min(best_val_loss, 20)):.1f})")
