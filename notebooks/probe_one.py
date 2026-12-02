import sys, numpy as np, torch, timm
from pathlib import Path
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
sys.path.append("../src")
from dataset import gather_samples
tag = sys.argv[1]
NAMES = {"dinov2_s": ("vit_small_patch14_dinov2.lvd142m", {"img_size": 224}), "dinov3_cnx": ("convnext_tiny.dinov3_lvd1689m", {}), "imagenet_cnx": ("convnext_tiny.fb_in1k", {})}
nm, kw = NAMES[tag]; dev = torch.device("cuda"); OUT = Path("../results/newmodels"); OUT.mkdir(parents=True, exist_ok=True)
m = timm.create_model(nm, pretrained=True, num_classes=0, **kw).to(dev).eval()
cfg = timm.data.resolve_model_data_config(m)
tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(cfg["mean"], cfg["std"])])
samples = gather_samples()
class DS(Dataset):
    def __len__(self): return len(samples)
    def __getitem__(self, i): return tf(Image.open(samples[i][0]).convert("RGB"))
out = []
with torch.no_grad():
    for x in DataLoader(DS(), batch_size=64, num_workers=4): out.append(m(x.to(dev)).cpu().numpy())
np.savez(OUT / f"feat_{tag}.npz", F=np.concatenate(out), y=np.array([y for _, y in samples]))
