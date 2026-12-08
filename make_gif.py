import math
from pathlib import Path

import torch
from PIL import Image

import pillow as renderer


def main():
    folder = Path(__file__).resolve().parent

    if not torch.xpu.is_available():
        raise RuntimeError("Intel XPU is required to render the GIF")

    device = torch.device("xpu")
    frame_count = 48
    frames = []
    with torch.inference_mode():
        target = renderer.camera_target(device)
        for frame_index in range(frame_count):
            angle = math.tau * frame_index / frame_count
            camera = target + torch.tensor(
                [3.6 * math.sin(angle), 1.35, 3.6 * math.cos(angle)],
                device=device,
                dtype=torch.float32,
            )
            frame = renderer.render_single_view(device, camera, target, tile_w=576, tile_h=432)
            pixels = (frame * 255).to(torch.uint8).cpu().numpy()
            frames.append(Image.fromarray(pixels))

    output = folder / "render_orbit_xpu.gif"
    frames[0].save(output, save_all=True, append_images=frames[1:], duration=80, loop=0)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
