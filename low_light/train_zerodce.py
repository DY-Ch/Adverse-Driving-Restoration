import glob
import os

import cv2
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from zerodce_calibrated import DCENet, ExposureCalibratedLoss


class LowLightDataset(Dataset):
    def __init__(self, img_dir: str, img_size: int = 256):
        img_paths = sorted(glob.glob(os.path.join(img_dir, "*.*")))
        self.tensors = []
        for p in img_paths:
            img = cv2.imread(p)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (img_size, img_size))
            self.tensors.append(torch.from_numpy(img).float().permute(2, 0, 1) / 255.0)

    def __len__(self):
        return len(self.tensors)

    def __getitem__(self, idx):
        return self.tensors[idx]


class L_color(nn.Module):
    def forward(self, x):
        mean_rgb = torch.mean(x, [2, 3], keepdim=True)
        mr, mg, mb = torch.split(mean_rgb, 1, dim=1)
        d_rg = torch.pow(mr - mg, 2)
        d_rb = torch.pow(mr - mb, 2)
        d_gb = torch.pow(mb - mg, 2)
        return torch.pow(
            torch.pow(d_rg, 2) + torch.pow(d_rb, 2) + torch.pow(d_gb, 2), 0.5
        ).mean()


class L_spa(nn.Module):
    def __init__(self):
        super().__init__()
        kernel_left = (
            torch.FloatTensor([[0, 0, 0], [-1, 1, 0], [0, 0, 0]])
            .unsqueeze(0)
            .unsqueeze(0)
        )
        kernel_right = (
            torch.FloatTensor([[0, 0, 0], [0, 1, -1], [0, 0, 0]])
            .unsqueeze(0)
            .unsqueeze(0)
        )
        kernel_up = (
            torch.FloatTensor([[0, -1, 0], [0, 1, 0], [0, 0, 0]])
            .unsqueeze(0)
            .unsqueeze(0)
        )
        kernel_down = (
            torch.FloatTensor([[0, 0, 0], [0, 1, 0], [0, -1, 0]])
            .unsqueeze(0)
            .unsqueeze(0)
        )
        self.register_buffer("weight_left", kernel_left)
        self.register_buffer("weight_right", kernel_right)
        self.register_buffer("weight_up", kernel_up)
        self.register_buffer("weight_down", kernel_down)
        self.pool = nn.AvgPool2d(4)

    def forward(self, org, enhance):
        org_mean = torch.mean(org, 1, keepdim=True)
        enhance_mean = torch.mean(enhance, 1, keepdim=True)
        org_pool = self.pool(org_mean)
        enhance_pool = self.pool(enhance_mean)

        d_org_left = F.conv2d(org_pool, self.weight_left, padding=1)
        d_org_right = F.conv2d(org_pool, self.weight_right, padding=1)
        d_org_up = F.conv2d(org_pool, self.weight_up, padding=1)
        d_org_down = F.conv2d(org_pool, self.weight_down, padding=1)

        d_enh_left = F.conv2d(enhance_pool, self.weight_left, padding=1)
        d_enh_right = F.conv2d(enhance_pool, self.weight_right, padding=1)
        d_enh_up = F.conv2d(enhance_pool, self.weight_up, padding=1)
        d_enh_down = F.conv2d(enhance_pool, self.weight_down, padding=1)

        return (
            torch.pow(d_org_left - d_enh_left, 2)
            + torch.pow(d_org_right - d_enh_right, 2)
            + torch.pow(d_org_up - d_enh_up, 2)
            + torch.pow(d_org_down - d_enh_down, 2)
        ).mean()


class L_exp_standard(nn.Module):
    def __init__(self, patch_size=16, mean_val=0.50):
        super().__init__()
        self.pool = nn.AvgPool2d(patch_size)
        self.mean_val = mean_val

    def forward(self, x):
        mean = self.pool(torch.mean(x, 1, keepdim=True))
        return torch.mean(torch.abs(mean - self.mean_val))


class L_TV(nn.Module):
    def forward(self, x):
        batch_size, _, h_x, w_x = x.size()
        count_h = (h_x - 1) * w_x
        count_w = h_x * (w_x - 1)
        h_tv = torch.pow((x[:, :, 1:, :] - x[:, :, : h_x - 1, :]), 2).sum()
        w_tv = torch.pow((x[:, :, :, 1:] - x[:, :, :, : w_x - 1]), 2).sum()
        return 2 * (h_tv / count_h + w_tv / count_w) / batch_size


def train_model(
    use_calibrated_loss: bool, save_path: str, epochs: int = 80, batch_size: int = 8
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = LowLightDataset("lol_dataset/our485/low", img_size=256)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    model = DCENet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)

    criterion_color = L_color().to(device)
    criterion_spa = L_spa().to(device)
    criterion_tv = L_TV().to(device)
    criterion_exp = (
        ExposureCalibratedLoss(patch_size=16, mean_val=0.50).to(device)
        if use_calibrated_loss
        else L_exp_standard(patch_size=16, mean_val=0.50).to(device)
    )

    mode_name = (
        "Calibrated Zero-DCE (Ours)"
        if use_calibrated_loss
        else "Standard Zero-DCE (Baseline)"
    )
    print(f"\n--- Start Training: {mode_name} | Device: {device} ---")

    model.train()
    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        for img_low in loader:
            img_low = img_low.to(device)
            enhanced, A = model(img_low)

            # Adjusted to official Zero-DCE balanced weights, enhancing color constancy to suppress greenish noise
            loss_tv = 1600 * criterion_tv(A)
            loss_spa = 1 * criterion_spa(img_low, enhanced)
            loss_col = 10 * criterion_color(enhanced)
            loss_exp = 10 * (
                criterion_exp(enhanced, img_low)
                if use_calibrated_loss
                else criterion_exp(enhanced)
            )

            total_loss = loss_tv + loss_spa + loss_col + loss_exp
            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            optimizer.step()
            epoch_loss += total_loss.item()

        if epoch % 20 == 0 or epoch == 1:
            print(
                f"Epoch [{epoch:02d}/{epochs:02d}] | Loss: {epoch_loss / len(loader):.4f}"
            )

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"Weights saved to: {save_path}")


if __name__ == "__main__":
    train_model(
        use_calibrated_loss=False, save_path="weights/zerodce_baseline.pth", epochs=80
    )
    train_model(
        use_calibrated_loss=True, save_path="weights/zerodce_calibrated.pth", epochs=80
    )
