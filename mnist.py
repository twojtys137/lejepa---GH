import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.transforms import v2
import timm, wandb, hydra, tqdm
from omegaconf import DictConfig
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from torchvision.ops import MLP
from torchvision.datasets import CIFAR10

from einstein_solid_gh import EinsteinSolidHead

# Używamy GPU jeśli jest, inaczej CPU
device = "cuda" if torch.cuda.is_available() else "cpu"


class SIGReg(torch.nn.Module):
    def __init__(self, knots=17):
        super().__init__()
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj):
        # proj: [V, N, D]
        A = torch.randn(proj.size(-1), 256, device=proj.device)
        A = A.div_(A.norm(p=2, dim=0))
        x_t = (proj @ A).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        statistic = (err @ self.weights) * proj.size(-2)
        return statistic.mean()


class ViTEncoder(nn.Module):
    def __init__(self, proj_dim=128):
        super().__init__()
        self.backbone = timm.create_model(
            "vit_small_patch8_224",
            pretrained=False,
            num_classes=512,
            drop_path_rate=0.1,
            img_size=128,
        )
        self.proj = MLP(512, [2048, 2048, proj_dim], norm_layer=nn.BatchNorm1d)

    def forward(self, x):
        # x: [N, V, C, H, W]
        N, V = x.shape[:2]
        emb = self.backbone(x.flatten(0, 1))  # [N*V, 512]
        proj = self.proj(emb).reshape(N, V, -1).transpose(0, 1)  # [V, N, D]
        return emb, proj


class HFDataset(torch.utils.data.Dataset):
    """
    Zamiast HuggingFace Imagenette używamy CIFAR-10 z torchvision.
    """

    def __init__(self, split, V=1):
        self.V = V
        train = split == "train"

        # Raw CIFAR-10 bez transformów (transform=None)
        self.ds = CIFAR10(root="data", train=train, download=True, transform=None)

        self.aug = v2.Compose(
            [
                v2.RandomResizedCrop(128, scale=(0.08, 1.0)),
                v2.RandomApply([v2.ColorJitter(0.8, 0.8, 0.8, 0.2)], p=0.8),
                v2.RandomGrayscale(p=0.2),
                v2.RandomApply([v2.GaussianBlur(kernel_size=7, sigma=(0.1, 2.0))]),
                v2.RandomApply([v2.RandomSolarize(threshold=128)], p=0.2),
                v2.RandomHorizontalFlip(),
                v2.ToImage(),
                v2.Resize(128),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

        self.test = v2.Compose(
            [
                v2.Resize(128),
                v2.CenterCrop(128),
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

    def __getitem__(self, i):
        img, label = self.ds[i]  # img = PIL.Image, label = int
        transform = self.aug if self.V > 1 else self.test
        img = img.convert("RGB")
        return torch.stack([transform(img) for _ in range(self.V)]), label

    def __len__(self):
        return len(self.ds)



@hydra.main(version_base=None)
def main(cfg: DictConfig):
    wandb.init(project="LeJEPA", config=dict(cfg))
    torch.manual_seed(0)

    train_ds = HFDataset("train", V=cfg.V)
    test_ds = HFDataset("validation", V=1)
    train = DataLoader(
        train_ds, batch_size=cfg.bs, shuffle=True, drop_last=True, num_workers=8
    )
    test = DataLoader(test_ds, batch_size=256, num_workers=8)

    # modules and loss
    net = ViTEncoder(proj_dim=cfg.proj_dim).to(device)
    probe = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 100)).to(device)
    sigreg = SIGReg().to(device)

    # Einstein head na latentach proj
    einstein_head = EinsteinSolidHead(
        latent_dim=cfg.proj_dim,
        gh_order=getattr(cfg, "einstein_gh_order", 3),
    ).to(device)
    einstein_lambda = float(getattr(cfg, "einstein_lambda", 0.0))

    # Optimizer and scheduler
    g1 = {"params": net.parameters(), "lr": cfg.lr, "weight_decay": 5e-2}
    g2 = {"params": probe.parameters(), "lr": 1e-3, "weight_decay": 1e-7}
    opt = torch.optim.AdamW([g1, g2])
    total_steps = len(train) * cfg.epochs
    warmup_steps = len(train)

    if total_steps <= warmup_steps:
        # Jeśli mamy tylko 1 epokę, rób sam warmup (bez cosinusa),
        # żeby nie było T_max=0
        scheduler = LinearLR(opt, start_factor=0.01, total_iters=total_steps)
    else:
        cosine_steps = total_steps - warmup_steps
        s1 = LinearLR(opt, start_factor=0.01, total_iters=warmup_steps)
        s2 = CosineAnnealingLR(opt, T_max=cosine_steps, eta_min=1e-3)
        scheduler = SequentialLR(opt, schedulers=[s1, s2], milestones=[warmup_steps])


    scaler = GradScaler(enabled=(device == "cuda"))

    # Training
    for epoch in range(cfg.epochs):
        net.train(), probe.train()
        for vs, y in tqdm.tqdm(train, total=len(train)):
            vs = vs.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            with autocast(device_type=device, dtype=torch.bfloat16 if device == "cuda" else torch.float32):
                emb, proj = net(vs)  # proj: [V, N, D]

                # LeJEPA: invariance + SIGReg
                inv_loss = (proj.mean(0) - proj).square().mean()
                sigreg_loss = sigreg(proj)
                lejepa_loss = sigreg_loss * cfg.lamb + inv_loss * (1 - cfg.lamb)

                # Einstein solid na latentach (średnia po widokach)
                z = proj.mean(0)                     # [N, D]
                einstein_energy = einstein_head(z)   # [N]
                einstein_loss = einstein_energy.mean()

                lejepa_loss = lejepa_loss + einstein_lambda * einstein_loss

                # Online probe
                y_rep, yhat = y.repeat_interleave(cfg.V), probe(emb.detach())
                probe_loss = F.cross_entropy(yhat, y_rep)

                loss = lejepa_loss + probe_loss

            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            scheduler.step()

            wandb.log(
                {
                    "train/probe": probe_loss.item(),
                    "train/lejepa": lejepa_loss.item(),
                    "train/sigreg": sigreg_loss.item(),
                    "train/inv": inv_loss.item(),
                    "train/einstein": einstein_loss.item(),
                }
            )

        # Evaluation
        net.eval(), probe.eval()
        correct = 0
        with torch.inference_mode():
            for vs, y in test:
                vs = vs.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with autocast(device_type=device, dtype=torch.bfloat16 if device == "cuda" else torch.float32):
                    logits = probe(net(vs)[0])
                    correct += (logits.argmax(1) == y).sum().item()
        wandb.log({"test/acc": correct / len(test_ds), "test/epoch": epoch})
    wandb.finish()


if __name__ == "__main__":
    main()
