import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class DCENet(nn.Module):
    """
    Zero-DCE core network architecture (~79K parameters)
    Outputs 8th-order pixel-wise curve parameter maps A_1 ~ A_8
    """

    def __init__(self, scale_factor: int = 1):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.scale_factor = scale_factor
        number_f = 32

        self.e_conv1 = nn.Conv2d(3, number_f, 3, 1, 1, bias=True)
        self.e_conv2 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv3 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv4 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv5 = nn.Conv2d(number_f * 2, number_f, 3, 1, 1, bias=True)
        self.e_conv6 = nn.Conv2d(number_f * 2, number_f, 3, 1, 1, bias=True)
        self.e_conv7 = nn.Conv2d(number_f * 2, 24, 3, 1, 1, bias=True)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Conv2d):
            nn.init.normal_(m.weight.data, 0.0, 0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias.data, 0.0)

    def enhance(self, x: torch.Tensor, x_r: torch.Tensor) -> torch.Tensor:
        # Corresponds to Proposal Eq. (4): LE_n(x) = LE_{n-1}(x) + A_n(x) * LE_{n-1}(x) * (1 - LE_{n-1}(x))
        r1, r2, r3, r4, r5, r6, r7, r8 = torch.split(x_r, 3, dim=1)
        x = x + r1 * x * (1.0 - x)
        x = x + r2 * x * (1.0 - x)
        x = x + r3 * x * (1.0 - x)
        x = x + r4 * x * (1.0 - x)
        x = x + r5 * x * (1.0 - x)
        x = x + r6 * x * (1.0 - x)
        x = x + r7 * x * (1.0 - x)
        enhance_image = x + r8 * x * (1.0 - x)
        return enhance_image

    def forward(self, x: torch.Tensor):
        if self.scale_factor == 1:
            x_down = x
        else:
            x_down = F.interpolate(
                x,
                scale_factor=1 / self.scale_factor,
                mode="bilinear",
                align_corners=False,
            )

        x1 = self.relu(self.e_conv1(x_down))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))
        x5 = self.relu(self.e_conv5(torch.cat([x3, x4], 1)))
        x6 = self.relu(self.e_conv6(torch.cat([x2, x5], 1)))
        x_r = torch.tanh(self.e_conv7(torch.cat([x1, x6], 1)))

        if self.scale_factor != 1:
            x_r = F.interpolate(
                x_r,
                scale_factor=self.scale_factor,
                mode="bilinear",
                align_corners=False,
            )

        enhance_image = self.enhance(x, x_r)
        return enhance_image, x_r


class ExposureCalibratedLoss(nn.Module):
    """
    Proposed 2 improved loss function (aligned with Proposal Section 5.1):
    Uses the input image's Dynamic Spatial Saliency Mask to re-weight L_exp.
    Reduces weight in high-luminance regions such as headlights/streetlights to prevent overexposure saturation,
    while maintaining high weight in dark road edges to ensure sufficient brightening.
    """

    def __init__(
        self,
        patch_size: int = 16,
        mean_val: float = 0.6,
        highlight_thresh: float = 0.65,
    ):
        super().__init__()
        self.pool = nn.AvgPool2d(patch_size)
        self.mean_val = mean_val
        self.highlight_thresh = highlight_thresh

    def forward(
        self, enhanced_img: torch.Tensor, raw_lowlight_img: torch.Tensor
    ) -> torch.Tensor:
        # Compute local average luminance Y_k of the output image
        y_out = torch.mean(enhanced_img, dim=1, keepdim=True)
        y_patch = self.pool(y_out)

        # Compute spatial saliency weight mask from raw input: reduce weight to 0.1 in highlight regions, maintain 1.0 in dark regions
        y_in = torch.mean(raw_lowlight_img, dim=1, keepdim=True)
        y_in_patch = self.pool(y_in)
        saliency_weight = torch.where(
            y_in_patch > self.highlight_thresh,
            torch.tensor(0.1, device=enhanced_img.device),
            torch.tensor(1.0, device=enhanced_img.device),
        )

        # Weighted exposure control loss
        l_exp_calibrated = torch.mean(
            saliency_weight * torch.abs(y_patch - self.mean_val)
        )
        return l_exp_calibrated


class ZeroDCEInferencer:
    def __init__(self, weights_path: str = None, device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = DCENet().to(self.device)
        if weights_path:
            state_dict = torch.load(weights_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
        self.model.eval()

    @torch.no_grad()
    def enhance_bgr(self, img_bgr: np.ndarray) -> np.ndarray:
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor_in = (
            torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).to(self.device)
        )

        enhanced_tensor, _ = self.model(tensor_in)
        enhanced_np = (
            enhanced_tensor.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy()
        )
        enhanced_bgr = cv2.cvtColor(
            (enhanced_np * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR
        )
        return enhanced_bgr
