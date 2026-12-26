"""CPU point-cloud renderer matching PyTorch3D's points rasterizer + alpha compositor.

PyTorch3D has no MPS kernel and its CPU rasterizer tests every point against every pixel, which is
impractical for the million-point clouds used here. This visits only the pixels each point can touch.
"""

import torch


def splat_points(
    cv_cam_poses_c2w,
    in_pointcloud,
    intrinsic,
    image_width: int,
    image_height: int,
    point_radius: float,
    points_per_pixel: int = 10,
):
    """Returns (rgb [B,3,H,W], depth [B,1,H,W]); depth is -1 and rgb is black where no point lands."""
    device = in_pointcloud.device
    cloud = in_pointcloud.float().cpu()
    xyz, rgb = cloud[:, :3], cloud[:, 3:6]
    K = intrinsic.float().cpu()
    # `point_radius` is in NDC units, where the shorter image side spans [-1, 1].
    radius = point_radius * min(image_height, image_width) / 2.0
    reach = int(radius + 1)

    rgbs, depths = [], []
    for c2w in cv_cam_poses_c2w.float().cpu():
        w2c = torch.inverse(c2w)
        cam = xyz @ w2c[:3, :3].T + w2c[:3, 3]
        front = cam[:, 2] > 1e-6
        cam, color = cam[front], rgb[front]
        u = K[0, 0] * cam[:, 0] / cam[:, 2] + K[0, 2]
        v = K[1, 1] * cam[:, 1] / cam[:, 2] + K[1, 2]
        near = (u > -radius) & (u < image_width + radius) & (v > -radius) & (v < image_height + radius)
        u, v, z, color = u[near], v[near], cam[near, 2], color[near]

        # Sort by depth once, so that a stable sort by pixel leaves each pixel's hits near-to-far.
        order = torch.argsort(z, stable=True)
        u, v, z, color = u[order], v[order], z[order], color[order]
        col, row = u.floor().long(), v.floor().long()

        pixels, points, weights = [], [], []
        for dy in range(-reach, reach + 1):
            for dx in range(-reach, reach + 1):
                x, y = col + dx, row + dy
                dist2 = (x + 0.5 - u) ** 2 + (y + 0.5 - v) ** 2
                hit = (dist2 < radius**2) & (x >= 0) & (x < image_width) & (y >= 0) & (y < image_height)
                idx = hit.nonzero(as_tuple=True)[0]
                pixels.append(y[idx] * image_width + x[idx])
                points.append(idx)
                weights.append(1.0 - dist2[idx] / radius**2)
        pixels, points, weights = torch.cat(pixels), torch.cat(points), torch.cat(weights)

        image = torch.zeros(image_height * image_width, 3)
        depth = torch.full((image_height * image_width,), -1.0)
        if pixels.numel():
            # key orders by pixel first, then by depth rank (point index after the depth sort)
            order = torch.argsort(pixels * len(z) + points)
            pixels, points, weights = pixels[order], points[order], weights[order]
            _, counts = torch.unique_consecutive(pixels, return_counts=True)
            first = torch.repeat_interleave(counts.cumsum(0) - counts, counts)
            rank = torch.arange(len(pixels)) - first
            depth[pixels[rank == 0]] = z[points[rank == 0]]

            remaining = torch.ones(image_height * image_width)
            for k in range(points_per_pixel):  # front-to-back alpha compositing
                sel = rank == k
                px, w = pixels[sel], weights[sel]
                image[px] += (remaining[px] * w)[:, None] * color[points[sel]]
                remaining[px] *= 1.0 - w

        rgbs.append(image.T.reshape(3, image_height, image_width))
        depths.append(depth.reshape(1, image_height, image_width))

    return torch.stack(rgbs).to(device), torch.stack(depths).to(device)
