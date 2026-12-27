# Changelog

## 0.2.0

- Diffusion no longer loses energy at the right and top edges.
- `divergence` now gives d2f/dx2 + d2f/dy2 (it computed mixed derivatives).
- NaN and infinite amounts are refused; an unstable diffusion rate does nothing and returns false.
- Interpolation and resampling hold the edge value instead of blending with zero.
- Grids over 2^26 cells give an empty field; huge radii and positions no longer panic.
- `create_field` returns the field it replaces.
- The description no longer mentions CUDA.
