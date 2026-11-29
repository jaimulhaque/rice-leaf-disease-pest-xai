import sys, copy, random, numpy as np, torch, torch.nn as nn, torch.optim as optim
from pathlib import Path
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
sys.path.append("../src")
from dataset import gather_samples, compute_class_weights, CLASSES
name, recipe, s = sys.argv[1], sys.argv[2], int(sys.argv[3])
dev = torch.device("cuda"); NC = len(CLASSES); OUT = Path("../results/recipe"); OUT.mkdir(parents=True, exist_ok=True)
samples = gather_samples(); labels = np.array([x[1] for x in samples]); all_idx = np.arange(len(samples))
random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
SZ = 256 if recipe == "r3_res" else 224
norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
if recipe == "r3_res":
    tf_tr = transforms.Compose([transforms.Resize(SZ + 32), transforms.RandomCrop(SZ), transforms.RandomHorizontalFlip(), transforms.RandomRotation(15), transforms.ColorJitter(0.2, 0.2, 0.2), transforms.ToTensor(), norm])
    tf_te = transforms.Compose([transforms.Resize(SZ + 32), transforms.CenterCrop(SZ), transforms.ToTensor(), norm])
else:
    tf_tr = transforms.Compose([transforms.Resize((224, 224)), transforms.RandomHorizontalFlip(), transforms.RandomRotation(15), transforms.ColorJitter(0.2, 0.2, 0.2), transforms.ToTensor(), norm])
    tf_te = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), norm])
class DS(Dataset):
    def __init__(s_, items, tf): s_.items, s_.tf = items, tf
    def __len__(s_): return len(s_.items)
    def __getitem__(s_, i): p, y = s_.items[i]; return s_.tf(Image.open(p).convert("RGB")), y
tv, te = train_test_split(all_idx, test_size=0.15, stratify=labels, random_state=s)
tr, va = train_test_split(tv, test_size=0.1765, stratify=labels[tv], random_state=s)
mk = lambda ids, tf, sh: DataLoader(DS([samples[i] for i in ids], tf), batch_size=32, shuffle=sh, num_workers=4, pin_memory=True)
tl, vl, el = mk(tr, tf_tr, True), mk(va, tf_te, False), mk(te, tf_te, False)
if name == "swin_tiny":
    m = models.swin_t(weights=models.Swin_T_Weights.IMAGENET1K_V1)
    if SZ != 224: print("Swin does not accept 256px input; skip"); sys.exit(3)
    m.head = nn.Linear(m.head.in_features, NC)
else:
    m = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1); m.classifier[2] = nn.Linear(m.classifier[2].in_features, NC)
m = m.to(dev)
w = torch.tensor(compute_class_weights([samples[i] for i in tr]), dtype=torch.float32).to(dev)
ls = 0.1 if recipe == "r2_ls" else 0.0
crit = nn.CrossEntropyLoss(weight=w, label_smoothing=ls)
opt = optim.AdamW(m.parameters(), lr=1e-4, weight_decay=0.05)
sch = optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3)
def epoch(loader, train):
    m.train() if train else m.eval(); tot, n = 0.0, 0
    with (torch.enable_grad() if train else torch.no_grad()):
        for x, y in loader:
            x, y = x.to(dev), y.to(dev)
            if train: opt.zero_grad()
            loss = crit(m(x), y)
            if train: loss.backward(); opt.step()
            tot += loss.item()*x.size(0); n += y.size(0)
    return tot/n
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
np.savez(OUT / f"{name}_{recipe}_s{s}.npz", test_idx=te, logits=L, gts=G, macro_f1=f1_score(G, L.argmax(1), average="macro"))
