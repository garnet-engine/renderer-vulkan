# Garnet Vulkan renderer

`require "garnet-renderer-vulkan"` provides `Garnet::Vulkan::Renderer` over the same [generic graphics values](../graphics/README.md) as OpenGL and Metal. The renderer depends on the general-purpose [Vulkan shard](../vulkan.cr/README.md), using its typed devices, descriptors, resources, command buffers and queues. No C++ bridge is required.

```crystal
renderer = Garnet::Vulkan::Renderer.new
begin
  output = renderer.render(draws, Garnet::Graphics::RenderTarget.new(256, 256))
  native = output.to_gpu(renderer)
  pixels = renderer.readback(output) # explicit readback only
ensure
  renderer.close
end
```

The [complete window example](../platform-glfw-vulkan/examples/primitives.cr) uses the separate GLFW Vulkan host. Offscreen use needs no window library.

The current Garnet profile implements indexed XY/UV triangles, rotated atlas regions, copied transforms, tint, nearest/linear clamp sampling, RGBA8 sRGB/linear inputs and straight/premultiplied alpha. Outputs are immutable versions of linear premultiplied RGBA8 textures with top-left coordinates. These constraints and the built-in shaders belong to this renderer, not the Vulkan API shard.

Texture and mesh preparation caches weakly reference generic source identities. Cache hits avoid opening IO; misses decode/upload through transient staging into device resources. Retained native outputs survive `evict`; `collect` reclaims expired cache entries. `present` also sweeps automatically every `auto_collect_interval` (two seconds by default; `nil` disables it), so removing content from a scene is enough to release its GPU copies once the GC has reclaimed the source. Explicit `close` invalidates renderer outputs and drops its native references. The Vulkan shard owns resource and submission lifetimes; retained native wrappers can keep allocations alive beyond renderer shutdown. Surface and swapchain teardown remains explicit so the host can safely destroy its window. GPU-native textures are reused on their producing renderer; foreign-device imports are rejected. Memory-backed sources retain their bytes by design; file-backed sources do not retain decoded data.

`Graphics::StreamingTexture` copies upload only what changed: after `StreamingTexture#update(rect, pixels)` the renderer copies each rectangle published since its last upload with a buffer-to-image copy of that region (the whole frame when it fell behind or the stream is mipmapped). `spec/streaming_rects_spec.cr` covers padded rows and several rectangles between frames.

The renderer is confined to its owner thread. Upload, rendering, readback and presentation currently wait for completion. Asynchronous frames, deferred retirement, custom material pipelines and render-thread orchestration remain future work. The general-purpose Vulkan shard leaves these decisions to its callers.

Requires Crystal 1.19.1+ and a Vulkan loader/driver. The 2D and 3D shaders are the SPIR-V that `garnet shaders build` generates into [graphics](../graphics/README.md#built-in-shader-programs) from one Slang source per program, so building needs no shader compiler. `scripts/check-vulkan gpu`, `parity` and `build` verify resources, compare all shared fixture channels against OpenGL within two byte levels, and build the window example. Run it with `GARNET_EXAMPLE_FRAMES=120 "${TMPDIR:-/tmp}/garnet-renderer-vulkan-example"`. Current hardware validation is macOS/MoltenVK; other OS, mobile and console targets are not yet validated.

### Windows

Building on Windows needs the MSVC toolchain and the [LunarG Vulkan SDK](https://vulkan.lunarg.com/sdk/home#windows). With `VULKAN_SDK` set, the Vulkan shard links `%VULKAN_SDK%\Lib\vulkan-1.lib` with no extra flags; see [its Windows setup](../vulkan.cr/README.md#windows). At run time, `vulkan-1.dll` comes from the GPU driver or the Vulkan runtime. Shaders ship as SPIR-V, so building needs no shader compiler.

Windows CI runs the renderer, debug-view and texture-format specs on `windows-latest` against Mesa's lavapipe software driver, registered under `HKLM\SOFTWARE\Khronos\Vulkan\Drivers`. The OpenGL parity spec needs a GLFW window with an OpenGL context, so it runs in the Linux job. lavapipe's JIT can fault under x64 emulation on Windows on Arm; set `GALLIUM_NOSSE=1` there.

## Compressed and HDR textures

Precomputed textures (KTX2 files from the texture importer, `.hdr`/`.exr`
environment maps; see [graphics](../graphics/README.md#compressed-and-hdr-textures))
upload their stored mip levels in the matching `VK_FORMAT_*` (the KTX2
Vulkan format numbers). The device enables `textureCompressionBC` and
`textureCompressionASTC_LDR` when it has them, and
`renderer.supports?(format)` reports formats whose UNORM and sRGB variants
both support sampled, linearly filtered, transfer-destination images.
Other formats are decoded to RGBA8 on the CPU before upload (ASTC on most
desktop GPUs, for instance). `spec/texture_formats_spec.cr` compares each
format's drawn mip levels with its CPU decoding.

## Mesh vertex streams

3D pipelines declare one vertex binding per stream, at locations 0-8:
position, UV set 0, normal, joint indices and weights, colour, then
`Mesh3D#extra_uvs` (UV sets 1-3) at 6-8. A mesh uploads only the streams it
has; the renderer's shared zero buffer stands in for the rest. Materials
pick a set per texture with `Material3D#uv_set` and `MaterialMap3D#uv_set`;
see the [shared contract](../graphics/README.md#depth-tested-scenes).
`spec/uv_sets_spec.cr` renders every set and an occlusion map on set 1.

## 3D multisampling

A `Frame3D` whose target has `RenderTarget#msaa` above 1 renders into multisampled color and `D32_SFLOAT` attachments, with pipelines and render passes built for that sample count. The last subpass resolves color into the returned image. When SSAO, edge lines or soft materials read depth, the opaque pass resolves depth (sample 0) into the single-sampled depth image they sample. That pass is created with `vkCreateRenderPass2` and `VkSubpassDescriptionDepthStencilResolve`, so it needs a Vulkan 1.2 device; the instance requests 1.2. On 1.1 devices, frames that read depth render single-sampled. Counts outside the device's `framebufferColorSampleCounts` and `framebufferDepthSampleCounts` are lowered to the largest supported one.

## Debug views and GPU timings

A color `Frame3D` with a `debug_view` other than `Lit` (see
[graphics](../graphics/README.md#debug-views-and-gpu-timings)) draws its main
scene pass with the built-in mesh fragment shader for every batch, ignoring custom
`Material3D#program`s. Shadow, depth and mask passes are unchanged.

Custom `Vertex3D` shaders and their per-draw parameters run in debug views,
shadow and camera depth, outline masks, normal/roughness and velocity passes.
This keeps their silhouettes aligned with the lit image. Motion vectors still
depend on the current and previous clip positions supplied by the shader.

- `Wireframe` uses pipeline variants with `VK_POLYGON_MODE_LINE`. The device
  enables `fillModeNonSolid` when it has it, and `renderer.wireframe_lines?`
  reports it. Without it, wireframe triangles are filled.
- `Overdraw` uses variants with additive (ONE, ONE) blending and the depth
  test and depth writes off.
- The other views change only the shader's debug-view uniform.

These variants are cached with the ordinary mesh pipelines.

`renderer.gpu_timings` returns a `Graphics::GPUTimings` when the graphics
queue family has nonzero `timestampValidBits` (which
`timestampComputeAndGraphics` guarantees) and `nil` otherwise. While it is
disabled, rendering records no queries, and turning it off frees the
query pool.

While it is enabled, each pass writes a pair of `vkCmdWriteTimestamp`s into
one query pool. The pool is ring-buffered over three frames, each with 256
queries; a pass that doesn't fit in its frame goes unmeasured. A frame
ends at `present`. On a device without a surface, it ends when an
outermost `render` returns.

Frames are read back with `vkGetQueryPoolResults` without WAIT, after their
submissions have completed. A frame whose results aren't ready is retried
at the next frame end and dropped when its slot comes round again. Ticks
are masked to the valid bits and scaled by `timestampPeriod`, and are
published in milliseconds once per resolved frame.

Passes are named as follows:

- `shadow`: shadow maps and their atlas.
- `reflection`: color frames with a clip plane, as planar reflections render.
- `scene`: the mesh passes.
- `ssao`: raw occlusion plus blur.
- `edges`: edge lines.
- `outline`: the mask frame and outline composite.
- `2d`: other 2D passes.

Set `frame.profile_label` on a color view before submission to identify
its mesh work separately from other views in the same frame. For example,
`"material.preview.17"` can identify a single preview run. SSAO and edge
lines keep their own names. Read `number, passes = timings.snapshot` and
sum matching entries within one resolved frame if the view draws in
multiple phases. A new label for each run keeps delayed results distinct.

```crystal
if timings = renderer.gpu_timings
  timings.enabled = true
  # ... render and present frames ...
  timings.latest.each { |pass| puts "#{pass.name}: #{pass.milliseconds.round(3)} ms" }
end
```

`spec/debug_views_spec.cr` checks every view's pixels and the timed passes.

## Mixed composition

This renderer also accepts `Graphics::Drawing`, including vector/mesh/image content, group opacity, alpha/luminance/inverted masks and viewport outputs. See [scene](../scene/README.md), [vector](../vector/README.md), and the [shared gallery](../graphics-testing/examples/composition.cr). Mask sampling and composition remain native GPU operations.

Gradient materials use local geometry coordinates and native fragment evaluation on this backend. Linear and centered radial gradients support pad/repeat/reflect spread and up to 16 stops. See the [shared paint contract](../graphics/README.md#gradient-paints) for interpolation and limits.

Image-pattern materials support per-axis repeat/reflect/pad/transparent addressing and local paint transforms. Native shaders honor atlas rotation/trim and filter premultiplied texels without atlas-neighbor bleed. Captured GPU textures are valid pattern sources; see the [image-pattern contract](../graphics/README.md#image-pattern-paints).

The shared composition pipeline also supports two-circle gradients, Gaussian blur, color-matrix effect chains and all sixteen isolated blend modes. See the [graphics effect contract](../graphics/README.md#group-effects-and-blending) for ordering, color space and limits. These are native GPU passes; optional Clipper2 geometry arrives as ordinary meshes.
