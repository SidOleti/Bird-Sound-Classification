import torchvision.models as tv
import torch.nn as nn
class BirdDS(torch.utils.data.Dataset):
    def __init__(self, X, y, idx, augment=False):
        self.X, self.y, self.idx, self.aug = X, y, idx, augment
    def __len__(self): return len(self.idx)
    def __getitem__(self, i):
        spec = np.ascontiguousarray(self.X[self.idx[i]])  # (1,128,T)
        if self.aug:
            # minimal SpecAug (freq & time masks)
            _, H, W = spec.shape
            fmask = random.randint(0, 16)
            tmask = random.randint(0, 24)
            spec[0,
                 random.randint(0, H - fmask - 1):][:, :][:, :fmask] = 0
            spec[0, :,
                 random.randint(0, W - tmask - 1):][:, tmask:] = 0
        return torch.from_numpy(spec), int(self.y[self.idx[i]])

train_ds = BirdDS(X, y, train_idx, augment=True)
val_ds   = BirdDS(X, y, val_idx)
test_ds  = BirdDS(X, y, test_idx)

train_ld = torch.utils.data.DataLoader(train_ds, 16, shuffle=True,  num_workers=0)
val_ld   = torch.utils.data.DataLoader(val_ds,   16, shuffle=False, num_workers=0)
test_ld  = torch.utils.data.DataLoader(test_ds,  16, shuffle=False, num_workers=0)
def make_resnet18(n_cls):
    net = tv.resnet18(weights=None)          # or weights='IMAGENET1K_V1' for transfer
    net.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)  # 1-channel spectrograms
    net.fc    = nn.Linear(512, n_cls)
    return net

model = make_resnet18(n_classes).to(DEVICE)
