import sys, copy, random, numpy as np, torch, torch.nn as nn, torch.optim as optim
from pathlib import Path
from PIL import Image, ImageFilter, ImageEnhance
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
sys.path.append("../src")
from dataset import gather_samples, compute_class_weights, CLASSES
mode, s = sys.argv[1], int(sys.argv[2])
dev = torch.device("cuda"); NC = len(CLASSES); OUT = Path("../results/shift"); OUT.mkdir(parents=True, exist_ok=True)
samples = gather_samples(); labels = np.array([x[1] for x in samples]); all_idx = np.arange(len(samples))
random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
aug_tf = transforms.Compose([transforms.RandomHorizontalFlip(), transforms.RandomRotation(15), transforms.ColorJitter(0.2, 0.2, 0.2), transforms.ToTensor(), norm])
base_tf = transforms.Compose([transforms.ToTensor(), norm])

def corners(a): return np.concatenate([a[:16, :16].reshape(-1, 3), a[:16, -16:].reshape(-1, 3), a[-16:, :16].reshape(-1, 3), a[-16:, -16:].reshape(-1, 3)])
def replace_bg(img, kind, rng):
    a = np.array(img).astype(np.float32); bg = np.median(corners(a), axis=0); leaf = np.abs(a - bg).max(2) > 40
    if kind == "gray": f = np.full(a.shape, 124.0, np.float32)
    elif kind == "noise": f = rng.uniform(0, 255, a.shape).astype(np.float32)
    elif kind == "color": f = np.tile(rng.uniform(0, 255, 3), (224, 224, 1)).astype(np.float32)
    else: f = np.array(Image.fromarray(rng.uniform(0, 255, (8, 8, 3)).astype(np.uint8)).resize((224, 224), Image.BICUBIC)).astype(np.float32)
    out = a.copy(); out[~leaf] = f[~leaf]; return Image.fromarray(out.clip(0, 255).astype(np.uint8))
def perturb(img, cond, rng):
    if cond == "clean": return img
    if cond in ("bg_gray", "bg_noise", "bg_texture"): return replace_bg(img, cond[3:], rng)
    if cond == "blur": return img.filter(ImageFilter.GaussianBlur(3))
    if cond == "dark": return ImageEnhance.Brightness(img).enhance(0.5)
    if cond == "bright": return ImageEnhance.Brightness(img).enhance(1.5)
class TrainDS(Dataset):
    def __init__(self, items): self.items = items
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        p, y = self.items[i]; img = Image.open(p).convert("RGB").resize((224, 224), Image.BILINEAR)
        rng = np.random.default_rng((torch.initial_seed() + i) % (2**32))
        if mode == "bgaug" and rng.random() < 0.8: img = replace_bg(img, ["color", "noise", "texture"][rng.integers(3)], rng)
        return aug_tf(img), y
class EvalDS(Dataset):
    def __init__(self, items, cond): self.items, self.cond = items, cond
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        p, y = self.items[i]; img = Image.open(p).convert("RGB").resize((224, 224), Image.BILINEAR)
        return base_tf(perturb(img, self.cond, np.random.default_rng(1000 + i))), y

tv, te = train_test_split(all_idx, test_size=0.15, stratify=labels, random_state=s)
tr, va = train_test_split(tv, test_size=0.1765, stratify=labels[tv], random_state=s)
Lst = lambda ids: [samples[i] for i in ids]
mk = lambda ds, sh: DataLoader(ds, batch_size=32, shuffle=sh, num_workers=4, pin_memory=True)
tl, vl = mk(TrainDS(Lst(tr)), True), mk(EvalDS(Lst(va), "clean"), False)
m = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1); m.classifier[2] = nn.Linear(m.classifier[2].in_features, NC); m = m.to(dev)
w = torch.tensor(compute_class_weights(Lst(tr)), dtype=torch.float32).to(dev)
crit = nn.CrossEntropyLoss(weight=w); opt = optim.Adam(m.parameters(), lr=1e-4)
sch = optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3)
def epoch(loader, train):
    m.train() if train else m.eval(); tot, n = 0.0, 0
    with (torch.enable_grad() if train else torch.no_grad()):
        for x, y in loader:
            x, y = x.to(dev), y.to(dev)
            if train: opt.zero_grad()
            loss = crit(m(x), y)
            if train: loss.backward(); opt.step()
            tot += loss.item() * x.size(0); n += y.size(0)
    return tot / n
best, bw, bad = float("inf"), copy.deepcopy(m.state_dict()), 0
for ep in range(30):
    epoch(tl, True); v = epoch(vl, False); sch.step(v)
    if v < best: best, bw, bad = v, copy.deepcopy(m.state_dict()), 0
    else:
        bad += 1
        if bad >= 7: break
m.load_state_dict(bw); m.eval()
def logits(ds):
    out = []
    with torch.no_grad():
        for x, _ in DataLoader(ds, batch_size=32, num_workers=4): out.append(m(x.to(dev)).cpu().numpy())
    return np.concatenate(out)
res = {"test_idx": te, "gts": labels[te]}
for c in ["clean", "bg_gray", "bg_noise", "bg_texture", "blur", "dark", "bright"]: res["L_" + c] = logits(EvalDS(Lst(te), c))
BASE = Path("/mnt/g/rice-leaf-disease-xai/data/external"); IMG = {".jpg", ".jpeg", ".png", ".bmp"}
EXT = {"Sethy": (BASE / "RiceLeafBD", {"Blast": "Rice Blast", "Tungro": "Rice Tungro"}), "RiceLeafBD": (BASE / "Sethy", {"Healthy Leaf": "Healthy", "Tungro Virus": "Rice Tungro"})}
for ds, (root, mp) in EXT.items():
    items = [(str(f), CLASSES.index(mp[f.parent.name])) for f in sorted(root.rglob("*")) if f.suffix.lower() in IMG and f.parent.name in mp]
    res["ext_" + ds] = logits(EvalDS(items, "clean")); res["extgt_" + ds] = np.array([y for _, y in items])
np.savez(OUT / f"convnext_{mode}_s{s}.npz", **res)
