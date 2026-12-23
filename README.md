# UniMGS

Supported platforms: Windows, Linux

On windows you require the Vulkan SDK. Install it here: https://vulkan.lunarg.com/sdk/home#windows

Run instructions:

```bash
git clone https://github.com/Rismosch/unimgs.git
cd unimgs
cargo run -r -- [splat/gltf ...]
```

# TODO 3DGS
- [ ] Define Gaussian data representation
- [ ] Load a basic PLY 3DGS file
- [ ] Project Gaussians and calculate 2D covariance
- [ ] Frustum culling and bounding rectangles
- [ ] Tile assignment
- [ ] Depth sorting / radix sort
- [ ] Quad rendering and alpha blending
- [ ] Spherical harmonics
- [ ] Debugging, validation, optimization

# TODO UniMGS
- [ ] Understand and reproduce the paper's compositing approach
- [ ] Integrate triangle fragments into depth ordering
- [ ] Implement triangle coverage / MSAA handling
- [ ] Implement depth-adjacent grouping
- [ ] Debugging and validation

# Roadmap
1. Days 1–2: Data and projection
   - Define GPU-side Gaussian representation.
   - Load a small PLY scene.
   - Implement covariance projection.
   - Render individual Gaussian quads.
2. Days 3–5: GPU preprocessing
   - Frustum culling.
   - Tile assignment.
   - Sorting.
   - Spherical harmonics.
3. Days 6–7: Functional 3DGS renderer
   - Alpha compositing.
   - Test with actual reconstructed scenes.
   - Fix rendering artifacts.
4. Days 8–10: UniMGS
   - Study the unified rasterization algorithm.
   - Integrate triangle fragments.
   - Implement coverage handling.
   - Implement depth-adjacent grouping.
5. Days 11–12: Engine integration
   - Integrate mesh data.
   - Add basic glTF loading.
   - Test mixed Gaussian/mesh scenes.
6. Days 13–14: Polish
   - Performance measurements.
   - Debug edge cases.
   - Clean up the implementation.
   - Document the rendering pipeline.
