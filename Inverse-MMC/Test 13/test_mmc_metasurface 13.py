import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from scipy.ndimage import distance_transform_edt, binary_opening, binary_closing, label

BASE_H = 120  # Resolution to preserve narrow acoustic slits/necks

def load_target_image(custom_path="real_paper.png", mode="auto"):
    """
    Loads an acoustic metasurface image preserving its native aspect ratio.
    mode='auto' detects:
      1) B&W density plots (e.g., S1-S8 from Table 1)
      2) Colored solid on white background (e.g., green/blue MMC plots)
      3) Neutral gray walls on colored COMSOL pressure-field plots (1.png / 2.png)
    """
    if not os.path.exists(custom_path):
        raise FileNotFoundError(f"Could not find {custom_path}")

    img_rgb = Image.open(custom_path).convert("RGB")
    orig_w, orig_h = img_rgb.size
    aspect = orig_w / float(orig_h)

    H = BASE_H
    W = int(np.clip(round(BASE_H * aspect), 60, 360))
    img_rgb = img_rgb.resize((W, H), Image.Resampling.BILINEAR)
    rgb = np.array(img_rgb, dtype=np.float32) / 255.0

    saturation = rgb.max(axis=-1) - rgb.min(axis=-1)
    brightness = rgb.mean(axis=-1)

    if mode == "auto":
        colored_frac = (saturation > 0.15).mean()
        white_frac   = ((saturation < 0.08) & (brightness > 0.94)).mean()
        gray_frac    = ((saturation < 0.08) & (brightness > 0.55) & (brightness <= 0.94)).mean()
        if colored_frac > 0.25 and white_frac < 0.15 and gray_frac > 0.08:
            detected_mode = "gray_on_color"
        elif colored_frac > 0.02:
            detected_mode = "color_on_white"
        else:
            detected_mode = "bw"
    else:
        detected_mode = mode

    print(f"Loading acoustic metasurface image: {custom_path} (detected={detected_mode})")

    if detected_mode == "gray_on_color":
        gray_wall = (saturation < 0.08) & (brightness > 0.55) & (brightness < 0.94)
        dark_edge = (saturation < 0.15) & (brightness < 0.30)
        mask = binary_closing(gray_wall | dark_edge, iterations=1)
        mask = binary_opening(mask, iterations=1)
        arr = mask.astype(np.float32)
    elif detected_mode == "color_on_white":
        dist_from_white = np.max(1.0 - rgb, axis=-1)
        arr = np.clip((dist_from_white - 0.12) / 0.15, 0.0, 1.0)
    else:
        arr = np.array(img_rgb.convert("L"), dtype=np.float32) / 255.0
        arr = 1.0 - arr  # Black = solid (1.0), White = air (0.0)
        arr = (arr > 0.45).astype(np.float32)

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
    a  = torch.clamp(P[:, 2].view(-1, 1, 1), min=0.010, max=a_max)
    b  = torch.clamp(P[:, 3].view(-1, 1, 1), min=0.007, max=0.45)
    th = P[:, 4].view(-1, 1, 1)

    dx = gx.unsqueeze(0) - xc
    dy = gy.unsqueeze(0) - yc
    cos_t, sin_t = torch.cos(th), torch.sin(th)
    x_rot =  dx * cos_t + dy * sin_t
    y_rot = -dx * sin_t + dy * cos_t

    u = torch.clamp(torch.abs(x_rot) / a, max=2.5)
    v = torch.clamp(torch.abs(y_rot) / b, max=2.5)
    return 1.0 - (u ** p_norm + v ** p_norm)

def render_single_ellipses(P_batch, gx, gy, W_phys=1.0, eps=0.02, p_norm=6.0):
    phi_i = _phi_superellipse(P_batch, gx, gy, W_phys=W_phys, p_norm=p_norm)
    return torch.sigmoid(phi_i / eps)

def render_mmc(P, gx, gy, W_phys=1.0, eps=0.025, p_norm=6.0):
    phi_i = _phi_superellipse(P, gx, gy, W_phys=W_phys, p_norm=p_norm)
    alpha = 30.0
    phi_max = (1.0 / alpha) * torch.logsumexp(alpha * phi_i, dim=0)
    return torch.sigmoid(phi_max / eps)

def compute_iou(rho_pred, targ_bin):
    pred_bin = (rho_pred > 0.5).float()
    inter = (pred_bin * targ_bin).sum()
    union = (pred_bin + targ_bin).clamp(0, 1).sum() + 1e-8
    return (inter / union).item()

def clamp_params_(P, W_phys=1.0):
    a_max = 0.65 * max(1.0, W_phys)
    with torch.no_grad():
        P[:, 0].clamp_(0.005, W_phys - 0.005)
        P[:, 1].clamp_(0.005, 0.995)
        P[:, 2].clamp_(0.010, a_max)
        P[:, 3].clamp_(0.007, 0.45)

def propose_next_strut_2d(rho_target, rho_curr, gx, gy, W_phys=1.0, p_norm=6.0):
    """
    Void-protected per-region residual proposal:
    - Convexity-gated bbox candidate (only if region fill_ratio >= 0.85).
    - Multi-width ray-marched candidates (median + 20th-percentile thickness) so
      wide bases never overflow narrow necks.
    - 2.5x void penalty prevents swallowing air channels on concave shapes.
    """
    H, W = rho_target.shape
    sx = W_phys / (W - 1)
    sy = 1.0 / (H - 1)
    px_size = sy
    a_max = 0.65 * max(1.0, W_phys)

    full_mask = (rho_target > 0.5).numpy().astype(np.float32)
    void_mask = 1.0 - full_mask
    res_mask  = ((rho_target > 0.5) & (rho_curr < 0.5)).numpy().astype(np.float32)

    if res_mask.sum() < 15:
        return None, 0.0

    dist_full = distance_transform_edt(full_mask) * px_size
    dist_res  = distance_transform_edt(res_mask) * px_size

    labeled, n_comp = label(res_mask)
    if n_comp == 0:
        return None, 0.0

    comp_areas = [(int((labeled == cid).sum()), cid) for cid in range(1, n_comp + 1)]
    comp_areas = [c for c in comp_areas if c[0] >= 12]
    comp_areas.sort(reverse=True)

    angles  = np.linspace(-np.pi / 2, np.pi / 2, 36, endpoint=False)
    max_ray = 0.75 * max(1.0, W_phys)
    steps   = np.linspace(0.0, max_ray, int(80 * max(1.0, W_phys)))
    cand_list = []

    for area_px, cid in comp_areas[:16]:
        ys, xs = np.where(labeled == cid)

        # 1) Direct axis-aligned bbox ONLY if the uncovered region is nearly convex/solid
        bbox_px = (xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)
        if (area_px / float(bbox_px)) >= 0.85:
            x_min, x_max = xs.min() * sx, xs.max() * sx
            y_min, y_max = ys.min() * sy, ys.max() * sy
            bx = 0.5 * (x_min + x_max)
            by = 0.5 * (y_min + y_max)
            hw = max(0.008, 0.5 * (x_max - x_min) + 0.45 * sx)
            hh = max(0.008, 0.5 * (y_max - y_min) + 0.45 * sy)
            if hw >= hh:
                cand_list.append([bx, by, min(hw, a_max), min(hh, 0.45), 0.0])
            else:
                cand_list.append([bx, by, min(hh, a_max), min(hw, 0.45), np.pi / 2])

        # 2) Ray-marched candidates seeded on this region's ridge
        d_vals = dist_res[ys, xs]
        ridge  = np.where(d_vals >= 0.65 * d_vals.max())[0]
        pick   = ridge[np.linspace(0, len(ridge) - 1, min(4, len(ridge)), dtype=int)]

        reg_props = []
        for p_idx in pick:
            x0 = xs[p_idx] * sx
            y0 = ys[p_idx] * sy
            for th in angles:
                cos_t, sin_t = np.cos(th), np.sin(th)

                xf = np.clip(np.round((x0 + steps * cos_t) / sx).astype(int), 0, W - 1)
                yf = np.clip(np.round((y0 + steps * sin_t) / sy).astype(int), 0, H - 1)
                f_out = np.where(full_mask[yf, xf] < 0.5)[0]
                t_pos = steps[f_out[0] - 1] if len(f_out) > 0 and f_out[0] > 0 else steps[-1]

                xb = np.clip(np.round((x0 - steps * cos_t) / sx).astype(int), 0, W - 1)
                yb = np.clip(np.round((y0 - steps * sin_t) / sy).astype(int), 0, H - 1)
                b_out = np.where(full_mask[yb, xb] < 0.5)[0]
                t_neg = steps[b_out[0] - 1] if len(b_out) > 0 and b_out[0] > 0 else steps[-1]

                a_est = 0.5 * (t_pos + t_neg)
                if a_est < 0.015:
                    continue

                t_mid = 0.5 * (t_pos - t_neg)
                xc = np.clip(x0 + t_mid * cos_t, 0.008, W_phys - 0.008)
                yc = np.clip(y0 + t_mid * sin_t, 0.008, 0.992)

                s_pts = np.linspace(-a_est * 0.85, a_est * 0.85, 20)
                sx_i = np.clip(np.round((xc + s_pts * cos_t) / sx).astype(int), 0, W - 1)
                sy_i = np.clip(np.round((yc + s_pts * sin_t) / sy).astype(int), 0, H - 1)

                d_line = dist_full[sy_i, sx_i]
                b_med = np.clip(np.median(d_line) - 0.2 * px_size, 0.008, 0.42)
                b_low = np.clip(np.percentile(d_line, 20) - 0.2 * px_size, 0.008, 0.42)
                cov   = res_mask[sy_i, sx_i].mean()

                # Score using conservative width so narrow necks stay clean
                reg_props.append(((a_est * b_low) * cov, [xc, yc, min(a_est, a_max), b_med, b_low, th]))

        reg_props.sort(key=lambda x: x[0], reverse=True)
        for _, (xc, yc, a_e, b_med, b_low, th) in reg_props[:3]:
            cand_list.append([xc, yc, a_e, b_med, th])
            if abs(b_low - b_med) > 0.005:
                cand_list.append([xc, yc, a_e, b_low, th])
            cand_list.append([xc, yc, a_e, max(0.008, 0.75 * b_low), th])

    if not cand_list:
        return None, 0.0

    top_P = torch.tensor(cand_list, dtype=torch.float32)

    with torch.no_grad():
        ell_masks = (render_single_ellipses(top_P, gx, gy, W_phys=W_phys, eps=0.02, p_norm=p_norm) > 0.5).float()
        res_t  = torch.tensor(res_mask)
        void_t = torch.tensor(void_mask)
        # 2.5x void penalty protects air channels/cavities from being swallowed
        gains  = (ell_masks * res_t).sum(dim=(1, 2)) - 2.5 * (ell_masks * void_t).sum(dim=(1, 2))
        best_i = torch.argmax(gains).item()
        return top_P[best_i].tolist(), gains[best_i].item()

def prune_redundant_components(P_np, targ_bin, gx, gy, W_phys, p_norm, iou_tol=0.003):
    """Drops tiny dots or redundant slivers whose removal lowers IoU by < iou_tol."""
    P_cur = P_np.copy()
    while len(P_cur) > 1:
        with torch.no_grad():
            full_iou = compute_iou(render_mmc(torch.tensor(P_cur), gx, gy, W_phys=W_phys, eps=0.025, p_norm=p_norm), targ_bin)

        order = np.argsort(P_cur[:, 2] * P_cur[:, 3])
        pruned_any = False
        for idx in order:
            sub = np.delete(P_cur, idx, axis=0)
            with torch.no_grad():
                sub_iou = compute_iou(render_mmc(torch.tensor(sub), gx, gy, W_phys=W_phys, eps=0.025, p_norm=p_norm), targ_bin)
            if full_iou - sub_iou < iou_tol:
                print(f"  - Pruned redundant component (area={P_cur[idx,2]*P_cur[idx,3]:.4f}, IoU change={(sub_iou-full_iou)*100:+.2f}%)")
                P_cur = sub
                pruned_any = True
                break
        if not pruned_any:
            break
    return P_cur

def fit_mmc_progressive(rho_target, gx, gy, W_phys=1.0, K_max=22, p_norm=6.0, min_gain_frac=0.004):
    targ_bin = (rho_target > 0.5).float()
    # Void-protective loss while growing K; unbiased MSE during final boundary polish
    grow_weights = torch.where(rho_target < 0.5, 2.5, 1.0)
    solid_area = targ_bin.sum().item()
    alpha = 30.0

    P_list = []
    rho_curr = torch.zeros_like(rho_target)
    curr_iou = 0.0

    for k in range(K_max):
        cand, gain = propose_next_strut_2d(rho_target, rho_curr, gx, gy, W_phys=W_phys, p_norm=p_norm)
        if cand is None or gain < max(18.0, min_gain_frac * solid_area):
            print(f"Stopping automatically at K={len(P_list)} (remaining 2D gain < {min_gain_frac*100:.1f}% solid area).")
            break

        # Stage A: Fit ONLY the newly added component with void protection
        P_new = torch.tensor([cand], dtype=torch.float32, requires_grad=True)
        opt_new = torch.optim.Adam([P_new], lr=0.010)
        sched_new = torch.optim.lr_scheduler.CosineAnnealingLR(opt_new, T_max=35, eta_min=0.001)

        if len(P_list) > 0:
            with torch.no_grad():
                phi_prev = (1.0 / alpha) * torch.logsumexp(
                    alpha * _phi_superellipse(torch.tensor(P_list, dtype=torch.float32), gx, gy, W_phys=W_phys, p_norm=p_norm),
                    dim=0
                )
        else:
            phi_prev = None

        for _ in range(35):
            opt_new.zero_grad()
            phi_new = _phi_superellipse(P_new, gx, gy, W_phys=W_phys, p_norm=p_norm)
            if phi_prev is not None:
                phi_all = torch.cat([phi_prev.unsqueeze(0), phi_new], dim=0)
                phi_max = (1.0 / alpha) * torch.logsumexp(alpha * phi_all, dim=0)
            else:
                phi_max = phi_new.squeeze(0)
            rho_hat = torch.sigmoid(phi_max / 0.025)
            loss = torch.mean(grow_weights * (rho_hat - rho_target) ** 2)
            loss.backward()
            opt_new.step()
            clamp_params_(P_new, W_phys=W_phys)
            sched_new.step()

        P_after_a = P_list + P_new.detach().tolist()
        with torch.no_grad():
            rho_after_a = render_mmc(torch.tensor(P_after_a, dtype=torch.float32), gx, gy, W_phys=W_phys, eps=0.025, p_norm=p_norm)
            iou_after_a = compute_iou(rho_after_a, targ_bin)

        # Stage B: Gentle joint polish with void protection (only kept if IoU improves)
        P_opt = torch.tensor(P_after_a, dtype=torch.float32, requires_grad=True)
        opt_joint = torch.optim.Adam([P_opt], lr=0.004)
        sched_joint = torch.optim.lr_scheduler.CosineAnnealingLR(opt_joint, T_max=25, eta_min=0.0005)

        for _ in range(25):
            opt_joint.zero_grad()
            rho_hat = render_mmc(P_opt, gx, gy, W_phys=W_phys, eps=0.025, p_norm=p_norm)
            loss = torch.mean(grow_weights * (rho_hat - rho_target) ** 2)
            loss.backward()
            opt_joint.step()
            clamp_params_(P_opt, W_phys=W_phys)
            sched_joint.step()

        with torch.no_grad():
            rho_after_b = render_mmc(P_opt.detach(), gx, gy, W_phys=W_phys, eps=0.025, p_norm=p_norm)
            iou_after_b = compute_iou(rho_after_b, targ_bin)

        if iou_after_b >= iou_after_a:
            P_cand, rho_cand, new_iou = P_opt.detach().tolist(), rho_after_b, iou_after_b
        else:
            P_cand, rho_cand, new_iou = P_after_a, rho_after_a, iou_after_a

        if new_iou < curr_iou + 0.0005:
            print(f"Skipping non-improving proposal (IoU {curr_iou*100:.2f}% -> {new_iou*100:.2f}%) — stopping at K={len(P_list)}.")
            break

        P_list = P_cand
        rho_curr = rho_cand
        curr_iou = new_iou
        print(f"  + Added Comp #{len(P_list):02d} | 2D Gain: {gain:5.0f} px | Current IoU: {curr_iou*100:.2f}%")
        if curr_iou >= 0.99:
            print(f"Reached >99.0% IoU at K={len(P_list)} — stopping early.")
            break

    # Final polish: gentle UNBIASED MSE so placed blocks & thin walls expand to crisp edges
    best_P_np = np.array(P_list, dtype=np.float32)
    best_iou  = curr_iou

    P_final_t = torch.tensor(best_P_np, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([P_final_t], lr=0.003)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80, eta_min=0.0003)

    for step in range(80):
        opt.zero_grad()
        rho_hat = render_mmc(P_final_t, gx, gy, W_phys=W_phys, eps=0.025, p_norm=p_norm)
        loss = torch.mean((rho_hat - rho_target) ** 2)
        loss.backward()
        opt.step()
        clamp_params_(P_final_t, W_phys=W_phys)
        sched.step()
        if (step + 1) % 20 == 0:
            with torch.no_grad():
                cur_i = compute_iou(render_mmc(P_final_t.detach(), gx, gy, W_phys=W_phys, eps=0.025, p_norm=p_norm), targ_bin)
                if cur_i >= best_iou:
                    best_iou  = cur_i
                    best_P_np = P_final_t.detach().numpy().copy()

    P_pruned = prune_redundant_components(best_P_np, targ_bin, gx, gy, W_phys, p_norm)

    with torch.no_grad():
        rho_final = render_mmc(torch.tensor(P_pruned, dtype=torch.float32), gx, gy, W_phys=W_phys, eps=0.025, p_norm=p_norm)
        final_iou = compute_iou(rho_final, targ_bin)
        final_mse = torch.mean((rho_final - rho_target) ** 2).item()

    return P_pruned, rho_final, final_iou, final_mse

def plot_superellipse(ax, xc, yc, a, b, th, p_norm, color):
    t = np.linspace(0, 2 * np.pi, 160)
    cos_t, sin_t = np.cos(t), np.sin(t)
    xr = a * np.sign(cos_t) * (np.abs(cos_t) ** (2.0 / p_norm))
    yr = b * np.sign(sin_t) * (np.abs(sin_t) ** (2.0 / p_norm))
    x = xc + xr * np.cos(th) - yr * np.sin(th)
    y = yc + xr * np.sin(th) + yr * np.cos(th)
    ax.plot(x, y, color=color, lw=2.2)
    ax.plot(xc, yc, 'o', color=color, markersize=4)

# ================= RUN EXP 08d: VOID-PROTECTED METASURFACE EXTRACTION =================
print("=== Exp 08d: Acoustic Metasurface MMC Extraction (Void-Protected Growth + Unbiased Polish) ===")
P_NORM = 6.0
IMAGE_PATH = "real_paper.png"

rho_target, aspect = load_target_image(IMAGE_PATH, mode="auto")
H, W = rho_target.shape
W_phys = W / float(H)
grid_x, grid_y = make_grid(H, W, W_phys)
print(f"Grid Resolution: {W}x{H} | Physical Domain: [0, {W_phys:.2f}] x [0, 1.00]")

P_final, rho_final, final_iou, final_mse = fit_mmc_progressive(
    rho_target, grid_x, grid_y, W_phys=W_phys, K_max=22, p_norm=P_NORM, min_gain_frac=0.004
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