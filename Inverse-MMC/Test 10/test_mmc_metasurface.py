import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from scipy.ndimage import distance_transform_edt, binary_opening, binary_closing

BASE_H = 120  # Higher resolution to preserve narrow acoustic slits/necks

def load_target_image(custom_path="real_paper.png", mode="auto"):
    """
    Modes:
      - 'auto': Standard B&W / colored solid on white background (use for 5.png S1-S8).
      - 'gray_on_color': Isolates neutral gray rigid walls + black outlines from
                         colored COMSOL pressure-field plots (use for 1.png & 2.png).
    """
    if not os.path.exists(custom_path):
        raise FileNotFoundError(f"Could not find {custom_path}")

    print(f"Loading acoustic metasurface image: {custom_path} (mode={mode})")
    img_rgb = Image.open(custom_path).convert("RGB")
    orig_w, orig_h = img_rgb.size
    aspect = orig_w / float(orig_h)

    H = BASE_H
    W = int(np.clip(round(BASE_H * aspect), 60, 360))
    img_rgb = img_rgb.resize((W, H), Image.Resampling.BILINEAR)
    rgb = np.array(img_rgb, dtype=np.float32) / 255.0

    saturation = rgb.max(axis=-1) - rgb.min(axis=-1)
    brightness = rgb.mean(axis=-1)

    if mode == "gray_on_color":
        # Neutral gray rigid walls + dark wall outlines; ignores green/red/blue field & purple ovals
        gray_wall = (saturation < 0.08) & (brightness > 0.55) & (brightness < 0.94)
        dark_edge = (saturation < 0.15) & (brightness < 0.30)
        mask = binary_closing(gray_wall | dark_edge, iterations=1)
        mask = binary_opening(mask, iterations=1)
        arr = mask.astype(np.float32)
    else:
        is_colored = (saturation > 0.15).mean() > 0.01
        if not is_colored:
            arr = np.array(img_rgb.convert("L"), dtype=np.float32) / 255.0
            # In 5.png (S1-S8), black = solid (0.0), white = air (1.0) -> invert
            arr = 1.0 - arr
            arr = np.where(arr < 0.25, 0.0, np.where(arr > 0.75, 1.0, arr))
        else:
            dist_from_white = np.max(1.0 - rgb, axis=-1)
            arr = np.clip((dist_from_white - 0.12) / 0.15, 0.0, 1.0)

    rho = torch.tensor(np.flipud(arr).copy(), dtype=torch.float32)
    return rho, aspect

def make_grid(H, W, W_phys):
    grid_y, grid_x = torch.meshgrid(
        torch.linspace(0.0, 1.0, H),
        torch.linspace(0.0, W_phys, W),
        indexing='ij'
    )
    return grid_x, grid_y

def _phi_superellipse(P, gx, gy, W_phys=1.0, p_norm=6.0):
    a_max = 0.65 * max(1.0, W_phys)
    xc = P[:, 0].view(-1, 1, 1)
    yc = P[:, 1].view(-1, 1, 1)
    a  = torch.clamp(P[:, 2].view(-1, 1, 1), min=0.015, max=a_max)
    b  = torch.clamp(P[:, 3].view(-1, 1, 1), min=0.015, max=0.45)
    th = P[:, 4].view(-1, 1, 1)

    dx = gx.unsqueeze(0) - xc
    dy = gy.unsqueeze(0) - yc
    cos_t, sin_t = torch.cos(th), torch.sin(th)
    x_rot =  dx * cos_t + dy * sin_t
    y_rot = -dx * sin_t + dy * cos_t

    # Clamp normalized distance before p_norm power to prevent float32 overflow at p=6..8
    u = torch.clamp(torch.abs(x_rot) / a, max=2.5)
    v = torch.clamp(torch.abs(y_rot) / b, max=2.5)
    return 1.0 - (u ** p_norm + v ** p_norm)

def render_single_ellipses(P_batch, gx, gy, W_phys=1.0, eps=0.03, p_norm=6.0):
    phi_i = _phi_superellipse(P_batch, gx, gy, W_phys=W_phys, p_norm=p_norm)
    return torch.sigmoid(phi_i / eps)

def render_mmc(P, gx, gy, W_phys=1.0, eps=0.035, p_norm=6.0):
    phi_i = _phi_superellipse(P, gx, gy, W_phys=W_phys, p_norm=p_norm)
    alpha = 30.0
    phi_max = (1.0 / alpha) * torch.logsumexp(alpha * phi_i, dim=0)
    return torch.sigmoid(phi_max / eps)

def clamp_params_(P, W_phys=1.0):
    a_max = 0.65 * max(1.0, W_phys)
    with torch.no_grad():
        P[:, 0].clamp_(0.01, W_phys - 0.01)
        P[:, 1].clamp_(0.01, 0.99)
        P[:, 2].clamp_(0.015, a_max)
        P[:, 3].clamp_(0.015, 0.45)

def propose_next_strut_2d(rho_target, rho_curr, gx, gy, W_phys=1.0, p_norm=6.0):
    H, W = rho_target.shape
    px_size = 1.0 / (H - 1)

    full_mask = (rho_target > 0.5).numpy().astype(np.float32)
    void_mask = 1.0 - full_mask
    res_mask  = ((rho_target > 0.5) & (rho_curr < 0.5)).numpy().astype(np.float32)

    dist_full = distance_transform_edt(full_mask) * px_size
    dist_res  = distance_transform_edt(res_mask) * px_size

    if dist_res.max() < 0.012 or res_mask.sum() < 15:
        return None, 0.0

    flat_idx = np.argsort(dist_res.ravel())[::-1][:100]
    cand_ys, cand_xs = np.unravel_index(flat_idx, full_mask.shape)

    angles  = np.linspace(-np.pi / 2, np.pi / 2, 36, endpoint=False)
    max_ray = 0.75 * max(1.0, W_phys)
    steps   = np.linspace(0.0, max_ray, int(80 * max(1.0, W_phys)))
    proposals = []

    for idx in range(0, len(cand_xs), 4):
        x0 = cand_xs[idx] * (W_phys / (W - 1))
        y0 = cand_ys[idx] * (1.0 / (H - 1))
        if dist_res[cand_ys[idx], cand_xs[idx]] < 0.010:
            continue

        for th in angles:
            cos_t, sin_t = np.cos(th), np.sin(th)

            xf = np.clip(np.round((x0 + steps * cos_t) * ((W - 1) / W_phys)).astype(int), 0, W - 1)
            yf = np.clip(np.round((y0 + steps * sin_t) * (H - 1)).astype(int), 0, H - 1)
            f_out = np.where(full_mask[yf, xf] < 0.5)[0]
            t_pos = steps[f_out[0] - 1] if len(f_out) > 0 and f_out[0] > 0 else steps[-1]

            xb = np.clip(np.round((x0 - steps * cos_t) * ((W - 1) / W_phys)).astype(int), 0, W - 1)
            yb = np.clip(np.round((y0 - steps * sin_t) * (H - 1)).astype(int), 0, H - 1)
            b_out = np.where(full_mask[yb, xb] < 0.5)[0]
            t_neg = steps[b_out[0] - 1] if len(b_out) > 0 and b_out[0] > 0 else steps[-1]

            a_est = 0.5 * (t_pos + t_neg)
            if a_est < 0.025:
                continue

            t_mid = 0.5 * (t_pos - t_neg)
            xc = np.clip(x0 + t_mid * cos_t, 0.02, W_phys - 0.02)
            yc = np.clip(y0 + t_mid * sin_t, 0.02, 0.98)

            s_pts = np.linspace(-a_est * 0.85, a_est * 0.85, 20)
            xs = np.clip(np.round((xc + s_pts * cos_t) * ((W - 1) / W_phys)).astype(int), 0, W - 1)
            ys = np.clip(np.round((yc + s_pts * sin_t) * (H - 1)).astype(int), 0, H - 1)

            b_est = np.clip(1.05 * np.median(dist_full[ys, xs]), 0.02, 0.42)
            quick_score = (a_est * b_est) * res_mask[ys, xs].mean()
            proposals.append((quick_score, [xc, yc, a_est, b_est, th]))

    if not proposals:
        return None, 0.0

    proposals.sort(key=lambda x: x[0], reverse=True)
    top_P = torch.tensor([p[1] for p in proposals[:25]], dtype=torch.float32)

    with torch.no_grad():
        ell_masks = (render_single_ellipses(top_P, gx, gy, W_phys=W_phys, eps=0.025, p_norm=p_norm) > 0.5).float()
        res_t  = torch.tensor(res_mask)
        void_t = torch.tensor(void_mask)
        # Higher void penalty (2.0x) protects narrow acoustic necks and cavities
        gains  = (ell_masks * res_t).sum(dim=(1, 2)) - 2.0 * (ell_masks * void_t).sum(dim=(1, 2))
        best_i = torch.argmax(gains).item()
        return top_P[best_i].tolist(), gains[best_i].item()

def fit_mmc_progressive(rho_target, gx, gy, W_phys=1.0, K_max=18, p_norm=6.0, min_gain_frac=0.005):
    targ_bin = (rho_target > 0.5).float()
    void_weights = torch.where(rho_target < 0.5, 2.0, 1.0)
    solid_area = targ_bin.sum().item()
    P_list = []
    rho_curr = torch.zeros_like(rho_target)

    for k in range(K_max):
        cand, gain = propose_next_strut_2d(rho_target, rho_curr, gx, gy, W_phys=W_phys, p_norm=p_norm)
        if cand is None or gain < min_gain_frac * solid_area:
            print(f"Stopping automatically at K={len(P_list)} (remaining 2D gain < {min_gain_frac*100:.1f}% solid area).")
            break

        P_list.append(cand)
        P_opt = torch.tensor(P_list, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([P_opt], lr=0.015)

        for _ in range(45):
            opt.zero_grad()
            rho_hat = render_mmc(P_opt, gx, gy, W_phys=W_phys, eps=0.035, p_norm=p_norm)
            loss = torch.mean(void_weights * (rho_hat - rho_target) ** 2)
            loss.backward()
            opt.step()
            clamp_params_(P_opt, W_phys=W_phys)

        P_list = P_opt.detach().tolist()
        with torch.no_grad():
            rho_curr = render_mmc(P_opt.detach(), gx, gy, W_phys=W_phys, eps=0.035, p_norm=p_norm)
            iou = (((rho_curr > 0.5).float() * targ_bin).sum() /
                   (((rho_curr > 0.5).float() + targ_bin).clamp(0, 1).sum() + 1e-8)).item()
        print(f"  + Added Comp #{len(P_list):02d} | 2D Gain: {gain:5.0f} px | Current IoU: {iou*100:.2f}%")
        if iou >= 0.97:
            print(f"Reached >97.0% IoU at K={len(P_list)} — stopping early.")
            break

    P_final_t = torch.tensor(P_list, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([P_final_t], lr=0.012)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=150)

    for _ in range(150):
        opt.zero_grad()
        rho_hat = render_mmc(P_final_t, gx, gy, W_phys=W_phys, eps=0.03, p_norm=p_norm)
        loss = torch.mean(void_weights * (rho_hat - rho_target) ** 2)
        loss.backward()
        opt.step()
        clamp_params_(P_final_t, W_phys=W_phys)
        sched.step()

    with torch.no_grad():
        rho_final = render_mmc(P_final_t.detach(), gx, gy, W_phys=W_phys, eps=0.03, p_norm=p_norm)
        final_iou = (((rho_final > 0.5).float() * targ_bin).sum() /
                     (((rho_final > 0.5).float() + targ_bin).clamp(0, 1).sum() + 1e-8)).item()
        final_mse = torch.mean((rho_final - rho_target) ** 2).item()

    return P_final_t.detach().numpy(), rho_final, final_iou, final_mse

def plot_superellipse(ax, xc, yc, a, b, th, p_norm, color):
    """Plots the exact superellipse boundary |x'/a|^p + |y'/b|^p = 1."""
    t = np.linspace(0, 2 * np.pi, 160)
    cos_t, sin_t = np.cos(t), np.sin(t)
    xr = a * np.sign(cos_t) * (np.abs(cos_t) ** (2.0 / p_norm))
    yr = b * np.sign(sin_t) * (np.abs(sin_t) ** (2.0 / p_norm))
    x = xc + xr * np.cos(th) - yr * np.sin(th)
    y = yc + xr * np.sin(th) + yr * np.cos(th)
    ax.plot(x, y, color=color, lw=2.2)
    ax.plot(xc, yc, 'o', color=color, markersize=4)

# ================= RUN EXP 08: ACOUSTIC METASURFACE EXTRACTION =================
print("=== Exp 08: Acoustic Metasurface Progressive MMC Extraction ===")
P_NORM = 6.0              # Hyperellipse p=6 fits rectilinear metasurface walls/cavities
SEGMENT_MODE = "auto"     # Use "auto" for 5.png (S1-S8); use "gray_on_color" for 1.png & 2.png
IMAGE_PATH = "real_paper.png"

rho_target, aspect = load_target_image(IMAGE_PATH, mode=SEGMENT_MODE)
H, W = rho_target.shape
W_phys = W / float(H)
grid_x, grid_y = make_grid(H, W, W_phys)
print(f"Grid Resolution: {W}x{H} | Physical Domain: [0, {W_phys:.2f}] x [0, 1.00]")

P_final, rho_final, final_iou, final_mse = fit_mmc_progressive(
    rho_target, grid_x, grid_y, W_phys=W_phys, K_max=18, p_norm=P_NORM, min_gain_frac=0.005
)

print(f"\nFinal Result | K={len(P_final)} Components | Overlap IoU: {final_iou*100:.2f}% | MSE: {final_mse:.5f}")
print("\nExtracted [K x 5] MMC Table (x_c, y_c, a, b, theta_rad):")
print(np.round(P_final, 3))

fig_w = max(13.0, 4.5 * W_phys * 2.2)
fig, axes = plt.subplots(1, 3, figsize=(min(fig_w, 18.0), 4.2))
titles = [
    "1. Acoustic Metasurface Target",
    f"2. Progressive MMC Fit (K={len(P_final)}, p={int(P_NORM)}, IoU {final_iou*100:.1f}%)",
    f"3. Extracted K={len(P_final)} Superellipse Scaffold"
]
for idx, img in enumerate([rho_target, rho_final, rho_target]):
    axes[idx].imshow(img.numpy(), cmap="gray_r", origin="lower", extent=[0, W_phys, 0, 1], vmin=0, vmax=1)
    axes[idx].set_aspect('equal')
    axes[idx].set_title(titles[idx], fontsize=10.5, fontweight="bold")
    axes[idx].set_xlim(0, W_phys); axes[idx].set_ylim(0, 1)

cmap = plt.get_cmap("tab20")
for k, (xc, yc, a, b, th) in enumerate(P_final):
    plot_superellipse(axes[2], xc, yc, a, b, th, P_NORM, cmap(k % 20))

plt.tight_layout()
plt.savefig("mmc_metasurface_result.png", dpi=200)
print("Saved figure to: mmc_metasurface_result.png")