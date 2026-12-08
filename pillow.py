import time
import torch
from PIL import Image


def scene_sdf(pts: torch.Tensor) -> torch.Tensor:
    """Compute signed distance field for a 3D torus + sphere assembly."""
    x, y, z = pts[..., 0], pts[..., 1], pts[..., 2]

    angle = 0.55
    ca = torch.cos(torch.tensor(angle, device=pts.device, dtype=pts.dtype))
    sa = torch.sin(torch.tensor(angle, device=pts.device, dtype=pts.dtype))
    xr = ca * x - sa * y
    yr = sa * x + ca * y
    q_r = torch.sqrt(xr * xr + z * z + 1e-8) - 1.26
    torus = torch.sqrt(q_r * q_r + yr * yr + 1e-8) - 0.384

    sphere = torch.sqrt((x - 0.45) ** 2 + (y + 0.08) ** 2 + (z - 0.35) ** 2 + 1e-8) - 0.576
    ripple = 0.015 * torch.sin(x * 14.0) * torch.cos(y * 14.0) * torch.sin(z * 14.0)
    return torch.minimum(torus, sphere) + ripple


def compute_normals(pts: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """Finite-difference 3D surface normals on hit points (H, W, 3)."""
    dx = torch.tensor([eps, 0.0, 0.0], device=pts.device, dtype=pts.dtype)
    dy = torch.tensor([0.0, eps, 0.0], device=pts.device, dtype=pts.dtype)
    dz = torch.tensor([0.0, 0.0, eps], device=pts.device, dtype=pts.dtype)

    gx = (scene_sdf(pts + dx) - scene_sdf(pts - dx)) / (2.0 * eps)
    gy = (scene_sdf(pts + dy) - scene_sdf(pts - dy)) / (2.0 * eps)
    gz = (scene_sdf(pts + dz) - scene_sdf(pts - dz)) / (2.0 * eps)

    normals = torch.stack([gx, gy, gz], dim=-1)
    return normals / torch.linalg.norm(normals, dim=-1, keepdim=True).clamp_min(1e-6)


def look_at_basis(cam_pos: torch.Tensor, target: torch.Tensor, device: torch.device):
    """Build camera right, up, and forward basis vectors."""
    up_ref = torch.tensor([0.0, 1.0, 0.0], device=device, dtype=torch.float32)
    forward = target - cam_pos
    forward = forward / torch.linalg.norm(forward).clamp_min(1e-6)
    right = torch.linalg.cross(forward, up_ref)
    if torch.linalg.norm(right) < 1e-4:
        up_ref = torch.tensor([0.0, 0.0, -1.0], device=device, dtype=torch.float32)
        right = torch.linalg.cross(forward, up_ref)
    right = right / torch.linalg.norm(right).clamp_min(1e-6)
    up = torch.linalg.cross(right, forward)
    up = up / torch.linalg.norm(up).clamp_min(1e-6)
    return right, up, forward


def render_single_view(
    device: torch.device,
    cam_pos: torch.Tensor,
    target: torch.Tensor,
    tile_w: int = 480,
    tile_h: int = 360,
    steps: int = 80,
):
    fov = 0.95
    right, up, forward = look_at_basis(cam_pos, target, device)

    ys, xs = torch.meshgrid(
        torch.linspace(1.0, -1.0, tile_h, device=device, dtype=torch.float32),
        torch.linspace(-tile_w / tile_h, tile_w / tile_h, tile_w, device=device, dtype=torch.float32),
        indexing="ij",
    )

    ray_dirs = (
        xs.unsqueeze(-1) * fov * right.view(1, 1, 3)
        + ys.unsqueeze(-1) * fov * up.view(1, 1, 3)
        + forward.view(1, 1, 3)
    )
    ray_dirs = ray_dirs / torch.linalg.norm(ray_dirs, dim=-1, keepdim=True).clamp_min(1e-6)

    t_vals = torch.linspace(1.2, 5.4, steps, device=device, dtype=torch.float32).view(steps, 1, 1, 1)
    pts = cam_pos.view(1, 1, 1, 3) + t_vals * ray_dirs.unsqueeze(0)

    sdf = scene_sdf(pts)
    hit_mask = sdf <= 0.0
    any_hit = hit_mask.any(dim=0)
    first_step = torch.argmax(hit_mask.to(torch.int32), dim=0)

    h_idx, w_idx = torch.meshgrid(
        torch.arange(tile_h, device=device),
        torch.arange(tile_w, device=device),
        indexing="ij",
    )
    hit_pts = pts[first_step, h_idx, w_idx]
    normals = compute_normals(hit_pts)

    light_dir = torch.tensor([0.55, 0.75, 0.65], device=device, dtype=torch.float32)
    light_dir = light_dir / torch.linalg.norm(light_dir)

    view_dir = cam_pos.view(1, 1, 3) - hit_pts
    view_dir = view_dir / torch.linalg.norm(view_dir, dim=-1, keepdim=True).clamp_min(1e-6)

    half_vec = light_dir.view(1, 1, 3) + view_dir
    half_vec = half_vec / torch.linalg.norm(half_vec, dim=-1, keepdim=True).clamp_min(1e-6)

    ndotl = torch.clamp((normals * light_dir.view(1, 1, 3)).sum(dim=-1, keepdim=True), min=0.0)
    spec = torch.clamp((normals * half_vec).sum(dim=-1, keepdim=True), min=0.0) ** 48.0

    base_rgb = torch.stack(
        [
            0.20 + 0.35 * torch.clamp(hit_pts[..., 0] * 0.5 + 0.5, 0.0, 1.0),
            0.45 + 0.35 * torch.clamp(hit_pts[..., 1] * 0.5 + 0.5, 0.0, 1.0),
            0.75 + 0.20 * torch.clamp(hit_pts[..., 2] * 0.5 + 0.5, 0.0, 1.0),
        ],
        dim=-1,
    )

    shaded = base_rgb * (0.18 + 0.85 * ndotl) + 0.75 * spec

    bg = torch.stack(
        [
            0.06 + 0.04 * (1.0 - ys),
            0.08 + 0.05 * (1.0 - ys),
            0.12 + 0.08 * (1.0 - ys),
        ],
        dim=-1,
    )

    out = torch.where(any_hit.unsqueeze(-1), shaded, bg)
    return torch.clamp(out, 0.0, 1.0)


def camera_target(device: torch.device) -> torch.Tensor:
    return torch.tensor([0.1, -0.02, 0.05], device=device, dtype=torch.float32)


def render_2x2_grid(device: torch.device, tile_w: int = 480, tile_h: int = 360, steps: int = 80):
    target = camera_target(device)

    # 4 distinct angles: Top-Left (front-high), Top-Right (right-side),
    # Bottom-Left (front-low), Bottom-Right (angled left-high)
    camera_positions = [
        torch.tensor([0.0, 1.4, 3.1], device=device, dtype=torch.float32),
        torch.tensor([3.1, 0.7, 0.4], device=device, dtype=torch.float32),
        torch.tensor([-0.6, -1.1, 3.1], device=device, dtype=torch.float32),
        torch.tensor([-2.6, 1.3, 1.7], device=device, dtype=torch.float32),
    ]

    tiles = [
        render_single_view(device, pos, target, tile_w=tile_w, tile_h=tile_h, steps=steps)
        for pos in camera_positions
    ]

    top_row = torch.cat([tiles[0], tiles[1]], dim=1)     # (tile_h, 2*tile_w, 3)
    bottom_row = torch.cat([tiles[2], tiles[3]], dim=1)  # (tile_h, 2*tile_w, 3)
    return torch.cat([top_row, bottom_row], dim=0)


def enlarge_to_4x4(image: Image.Image, scale: float = 1.5) -> Image.Image:
    tile_w, tile_h = image.width // 2, image.height // 2
    enlarged_w, enlarged_h = round(tile_w * scale), round(tile_h * scale)
    enlarged_grid = Image.new(image.mode, (4 * enlarged_w, 4 * enlarged_h))

    for row in range(2):
        for col in range(2):
            left, top = col * tile_w, row * tile_h
            tile = image.crop((left, top, left + tile_w, top + tile_h))
            tile = tile.resize((enlarged_w, enlarged_h), Image.Resampling.LANCZOS)
            for repeat_row in (row, row + 2):
                for repeat_col in (col, col + 2):
                    enlarged_grid.paste(tile, (repeat_col * enlarged_w, repeat_row * enlarged_h))

    return enlarged_grid


if __name__ == "__main__":
    if not torch.xpu.is_available():
        raise RuntimeError("XPU not available")

    start = time.perf_counter()
    with torch.inference_mode():
        xpu_grid = render_2x2_grid(torch.device("xpu"))
        pixels = (xpu_grid * 255).to(torch.uint8).cpu().numpy()
    print(f"[xpu] Render and pixel transfer: {time.perf_counter() - start:.3f}s")

    image = Image.fromarray(pixels)
    enlarged_grid = enlarge_to_4x4(image)
    enlarged_grid.save("render_4x4_xpu.png")
    print(f"Saved render_4x4_xpu.png ({enlarged_grid.width}x{enlarged_grid.height} 4x4 multi-angle grid)")
