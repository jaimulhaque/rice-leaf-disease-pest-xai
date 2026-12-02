import sys, copy, random, numpy as np, torch, torch.nn as nn, torch.optim as optim, timm
from pathlib import Path
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
sys.path.append("../src")
from dataset import gather_samples, compute_class_weights, CLASSES
tag, s = sys.argv[1], int(sys.argv[2])
NAMES = {"convnextv2_tiny": "convnextv2_tiny.fcmae_ft_in1k", "efficientnetv2_s": "efficientnetv2_rw_s.ra2_in1k", "mobilenetv4_m": "mobilenetv4_conv_medium.e500_r224_in1k"}
dev = torch.device("cuda"); NC = len(CLASSES); OUT = Path("../results/newmodels"); OUT.mkdir(parents=True, exist_ok=True)
samples = gather_samples(); labels = np.array([x[1] for x in samples]); all_idx = np.arange(len(samples))
random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
m = timm.create_model(NAMES[tag], pretrained=True, num_classes=NC).to(dev)
cfg = timm.data.resolve_model_data_config(m); norm = transforms.Normalize(cfg["mean"], cfg["std"])
tf_tr = transforms.Compose([transforms.Resize((224, 224)), transforms.RandomHorizontalFlip(), transforms.RandomRotation(15), transforms.ColorJitter(0.2, 0.2, 0.2), transforms.ToTensor(), norm])
tf_te = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), norm])
class DS(Dataset):
    def __init__(self, items, tf): self.items, self.tf = items, tf
    def __len__(self): return len(self.items)
    def __getitem__(self, i): p, y = self.items[i]; return self.tf(Image.open(p).convert("RGB")), y
tv, te = train_test_split(all_idx, test_size=0.15, stratify=labels, random_state=s)
tr, va = train_test_split(tv, test_size=0.1765, stratify=labels[tv], random_state=s)
Lst = lambda ids: [samples[i] for i in ids]
mk = lambda tf, ids, sh: DataLoader(DS(Lst(ids), tf), batch_size=32, shuffle=sh, num_workers=4, pin_memory=True)
tl, vl, el = mk(tf_tr, tr, True), mk(tf_te, va, False), mk(tf_te, te, False)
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
m.load_state_dict(bw); m.eval(); L, G = [], []
with torch.no_grad():
    for x, y in el: L.append(m(x.to(dev)).cpu().numpy()); G += y.tolist()
L = np.concatenate(L); G = np.array(G)
np.savez(OUT / f"{tag}_s{s}.npz", test_idx=te, logits=L, gts=G, macro_f1=f1_score(G, L.argmax(1), average="macro"))
