# train_unet.py
# Usage: python train_unet.py --imgs uploads/train_images --masks uploads/train_masks --out models/colony_seg.pt
import os
from pathlib import Path
import argparse
import random
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF
from PIL import Image

# simple UNet
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.conv(x)

class UNetSmall(nn.Module):
    def __init__(self):
        super().__init__()
        self.d1 = DoubleConv(3,32)
        self.pool = nn.MaxPool2d(2)
        self.d2 = DoubleConv(32,64)
        self.d3 = DoubleConv(64,128)
        self.up2 = nn.ConvTranspose2d(128,64,2,stride=2)
        self.up1 = nn.ConvTranspose2d(64,32,2,stride=2)
        self.outc = nn.Conv2d(32,1,1)

    def forward(self, x):
        x1 = self.d1(x)
        x2 = self.d2(self.pool(x1))
        x3 = self.d3(self.pool(x2))
        x = self.up2(x3)
        x = torch.cat([x,x2], dim=1)
        x = self.up1(x)
        x = torch.cat([x,x1], dim=1)
        x = self.outc(x)
        return x

# Dataset for image/mask pairs
class PairDataset(Dataset):
    def __init__(self, img_dir, mask_dir, size=(512,512)):
        self.imgs = sorted([p for p in Path(img_dir).iterdir() if p.suffix.lower() in ('.png','.jpg','.jpeg')])
        self.masks = sorted([p for p in Path(mask_dir).iterdir() if p.suffix.lower() in ('.png','.jpg','.jpeg')])
        self.size = size
        assert len(self.imgs) == len(self.masks), "Image and mask counts must match"
    def __len__(self): return len(self.imgs)
    def __getitem__(self, idx):
        img = Image.open(self.imgs[idx]).convert('RGB').resize(self.size)
        mask = Image.open(self.masks[idx]).convert('L').resize(self.size)
        # random flip
        if random.random() > 0.5:
            img = TF.hflip(img); mask = TF.hflip(mask)
        img_t = TF.to_tensor(img)
        mask_t = TF.to_tensor(mask)
        mask_t = (mask_t>0.5).float()
        return img_t, mask_t

def dice_loss(pred, target, eps=1e-6):
    pred = torch.sigmoid(pred)
    num = 2*(pred*target).sum(dim=(1,2,3))
    den = (pred+target).sum(dim=(1,2,3)) + eps
    return 1 - (num/den).mean()

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ds = PairDataset(args.imgs, args.masks, size=(args.img_size,args.img_size))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    net = UNetSmall().to(device)
    opt = optim.Adam(net.parameters(), lr=1e-3)
    best_loss = 1e9

    for epoch in range(args.epochs):
        net.train()
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        running_loss = 0
        for img, mask in pbar:
            img = img.to(device); mask = mask.to(device)
            pred = net(img)
            loss = dice_loss(pred, mask)
            opt.zero_grad(); loss.backward(); opt.step()
            running_loss += loss.item()
            pbar.set_postfix(loss=running_loss/(pbar.n+1))
        avg = running_loss/len(loader)
        print(f"Epoch {epoch+1} avg loss {avg:.4f}")
        if avg < best_loss:
            best_loss = avg
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            torch.save(net.state_dict(), args.out)
            print("Saved best model to", args.out)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--imgs', default='uploads/train_images')
    parser.add_argument('--masks', default='uploads/train_masks')
    parser.add_argument('--out', default='models/colony_seg.pt')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--img_size', type=int, default=512)
    args = parser.parse_args()
    train(args)
