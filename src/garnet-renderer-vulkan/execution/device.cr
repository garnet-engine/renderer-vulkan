module Garnet::Vulkan::Execution
  class Device
    # Every 2D fragment stage's own parameter block shares this binding.
    PARAMS_BINDING_2D = Graphics::Draw2DUniforms::PARAMS_BINDING.to_u32
    AUX_BINDING_2D    = Graphics::Shaders::Draw2D::BINDINGS["auxImage"].to_u32
    MAX_IN_FLIGHT     = 3

    def self.vk_color_format(format : Graphics::ColorFormat) : Int32
      case format
      in .rgba8?         then VK::FORMAT_R8G8B8A8_UNORM
      in .rgba16_f?      then VK::FORMAT_R16G16B16A16_SFLOAT
      in .r8?            then VK::FORMAT_R8_UNORM
      in .rg8?           then VK::FORMAT_R8G8_UNORM
      in .rg16_f?        then VK::FORMAT_R16G16_SFLOAT
      in .r11_g11_b10_f? then VK::FORMAT_B10G11R11_UFLOAT_PACK32
      end
    end

    private record PendingSubmit,
      fence : V::Fence,
      buffers : Array(Buffer),
      raw : Array(V::Resource)

    record StorageTexture, texture : Texture
    alias ComputeResource = Bytes | Buffer | StorageTexture | Texture

    getter? closed = false
    @passes = {} of Graphics::ColorFormat => V::RenderPass
    # 2D pipelines by format, fragment stage and blend mode, built per
    # format and stage on first use.
    @pipelines = {} of Tuple(Graphics::ColorFormat, Graphics::Draw2DStage, Graphics::DirectBlend) => V::Pipeline
    @compute_pipelines = {} of Tuple(String, UInt64, Array(Tuple(Int32, Int32))) => Tuple(V::DescriptorSetLayout, V::PipelineLayout, V::Pipeline)
    @pending_submits = Deque(PendingSubmit).new
    @free_fences = [] of V::Fence
    @staging_2d = [] of Buffer
    private UNIFORM_SLAB_SIZE = 256_u64 * 1024
    @uniform_slab_2d : Buffer?
    @uniform_slab_map_2d : V::MappedMemory?
    @uniform_slab_pos_2d = 0_u64
    @default_paint_2d : Buffer?
    @bound_pipeline_2d : Tuple(Graphics::Draw2DStage, Graphics::DirectBlend)? = nil
    @bound_positions_2d : Buffer? = nil
    @bound_uvs_2d : Buffer? = nil
    @bound_indices_2d : Buffer? = nil
    @family = 0_u32
    @properties = V::PhysicalDeviceProperties.new
    @memory = V::PhysicalDeviceMemoryProperties.new
    @active : V::CommandBuffer?
    @framebuffer : V::Framebuffer?
    @active_output : Texture?
    @active_format = Graphics::ColorFormat::RGBA8
    @descriptors = [] of V::DescriptorPool
    @descriptor_used = 0
    @owner = Thread.current
    @surface : V::SurfaceKHR?
    @samplers_2d = {} of Graphics::Sampler => V::Sampler
    # Whether RGBA8 UNORM / sRGB images support linear blits, which mip
    # generation needs; without them the chain is built on the CPU.
    @blit_mipmaps = {false, false}
    # The device's maxSamplerAnisotropy when samplerAnisotropy is enabled, else 1.
    getter max_anisotropy = 1_f32
    # :nodoc:
    # Builds mip chains on the CPU even where blits are supported (tests).
    property cpu_mipmaps = false
    @texture_formats = Set(Graphics::TextureFormat).new

    # Whether the device samples *format* (with linear filtering, in its
    # UNORM and sRGB variants): BCn and ASTC when the device has the
    # `textureCompressionBC` or `textureCompressionASTC_LDR` feature.
    def supports?(format : Graphics::TextureFormat) : Bool
      @texture_formats.includes?(format)
    end

    {% for name, type in {instance: V::Instance, handle: V::Device, physical: V::PhysicalDevice, queue: V::Queue, pool: V::CommandPool, pass: V::RenderPass, bindings: V::DescriptorSetLayout, layout: V::PipelineLayout, nearest: V::Sampler, linear: V::Sampler} %}
      @{{name.id}} : ::{{type}}?
      def {{name.id}} : ::{{type}}
        @{{name.id}}.not_nil!
      end
    {% end %}

    def initialize
      setup_instance([] of String)
      setup_device
    rescue error
      close
      raise error
    end

    def self.for_surface(extensions : Array(String), & : V::Instance -> V::SurfaceKHR) : Device
      new(extensions) { |instance| yield instance }
    end

    private def initialize(extensions : Array(String), & : V::Instance -> V::SurfaceKHR)
      setup_instance(extensions)
      @surface = yield instance
      setup_device
    rescue error
      close
      raise error
    end

    def device_name : String
      check
      @properties.device_name
    end

    def upload_buffer(bytes : Bytes) : Buffer
      check
      staging = allocate_buffer(bytes.size.to_u64, VK::BUFFER_USAGE_TRANSFER_SRC_BIT, host: true)
      copy_host(staging, bytes, write: true)
      output = allocate_buffer(bytes.size.to_u64, VK::BUFFER_USAGE_TRANSFER_DST_BIT | VK::BUFFER_USAGE_VERTEX_BUFFER_BIT | VK::BUFFER_USAGE_INDEX_BUFFER_BIT)
      command(buffers: [staging]) do |cmd|
        cmd.copy_buffer(staging.handle, output.handle, [V::BufferCopy.new(size: bytes.size.to_u64)])
        barrier = V::MemoryBarrier.new(src_access_mask: VK::ACCESS_TRANSFER_WRITE_BIT, dst_access_mask: VK::ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK::ACCESS_INDEX_READ_BIT)
        cmd.pipeline_barrier(VK::PIPELINE_STAGE_TRANSFER_BIT, VK::PIPELINE_STAGE_VERTEX_INPUT_BIT, 0_u32, [barrier], [] of V::BufferMemoryBarrier, [] of V::ImageMemoryBarrier)
      end
      output
    end

    def make_storage_buffer(bytes : Bytes) : Buffer
      check
      alloc = {bytes.size, 4}.max
      usage = VK::BUFFER_USAGE_STORAGE_BUFFER_BIT | VK::BUFFER_USAGE_TRANSFER_SRC_BIT | VK::BUFFER_USAGE_TRANSFER_DST_BIT
      buf = allocate_buffer(alloc.to_u64, usage, host: true)
      copy_host(buf, bytes, write: true) unless bytes.empty?
      buf
    end

    def read_storage_buffer(buffer : Buffer, size : Int32) : Bytes
      check_resource(buffer)
      wait_pending_submits
      return Bytes.empty if size <= 0
      result = Bytes.new(size)
      copy_host(buffer, result, write: false)
      result
    end

    def make_storage_image(width : Int32, height : Int32, format : Graphics::ColorFormat) : StorageTexture
      check
      tex = allocate_texture(width, height, false, target: false, format: Device.vk_color_format(format), storage: true)
      command do |cmd|
        image_barrier(cmd, tex, VK::IMAGE_LAYOUT_UNDEFINED, VK::IMAGE_LAYOUT_GENERAL,
          0_u32, VK::ACCESS_SHADER_READ_BIT | VK::ACCESS_SHADER_WRITE_BIT,
          VK::PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK::PIPELINE_STAGE_COMPUTE_SHADER_BIT)
      end
      StorageTexture.new(tex)
    end

    def dispatch_compute(shader : Graphics::ComputeShader, groups : Tuple(Int32, Int32, Int32),
                         bindings : Array(Tuple(Int32, ComputeResource))) : Nil
      check
      raise Graphics::Error.new("Compute dispatch during an active render pass") if @active
      signature = bindings.map do |(slot, res)|
        dtype = case res
                when Bytes          then VK::DESCRIPTOR_TYPE_UNIFORM_BUFFER
                when Buffer         then VK::DESCRIPTOR_TYPE_STORAGE_BUFFER
                when StorageTexture then VK::DESCRIPTOR_TYPE_STORAGE_IMAGE
                else                     VK::DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                end
        {slot, dtype}
      end
      set_layout, pipe_layout, pipeline = compute_pipeline(shader, signature)
      pool_counts = {} of Int32 => UInt32
      signature.each { |(_, dtype)| pool_counts[dtype] = (pool_counts[dtype]? || 0_u32) + 1_u32 }
      pool_sizes = pool_counts.map { |dtype, count| V::DescriptorPoolSize.new(type: dtype, descriptor_count: count) }
      pool_sizes << V::DescriptorPoolSize.new(type: VK::DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptor_count: 1_u32) if pool_sizes.empty?
      desc_pool = handle.create_descriptor_pool(V::DescriptorPoolCreateInfo.new(max_sets: 1_u32, pool_sizes: pool_sizes))
      set = handle.allocate_descriptor_sets(V::DescriptorSetAllocateInfo.new(descriptor_pool: desc_pool, set_layouts: [set_layout])).first
      temp_buffers = [] of Buffer
      writes = bindings.map do |(slot, res)|
        compute_descriptor_write(set, slot.to_u32, res, temp_buffers)
      end
      handle.update_descriptor_sets(writes, [] of V::CopyDescriptorSet) unless writes.empty?
      command(buffers: temp_buffers, raw: [desc_pool.as(V::Resource)]) do |cmd|
        cmd.bind_pipeline(VK::PIPELINE_BIND_POINT_COMPUTE, pipeline)
        cmd.bind_descriptor_sets(VK::PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0_u32, [set], [] of UInt32)
        cmd.dispatch(groups[0].to_u32, groups[1].to_u32, groups[2].to_u32)
        barrier = V::MemoryBarrier.new(
          src_access_mask: VK::ACCESS_SHADER_WRITE_BIT,
          dst_access_mask: VK::ACCESS_SHADER_READ_BIT | VK::ACCESS_HOST_READ_BIT | VK::ACCESS_TRANSFER_READ_BIT
        )
        cmd.pipeline_barrier(
          VK::PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          VK::PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK::PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK::PIPELINE_STAGE_HOST_BIT | VK::PIPELINE_STAGE_TRANSFER_BIT,
          0_u32, [barrier], [] of V::BufferMemoryBarrier, [] of V::ImageMemoryBarrier
        )
      end
    end

    private def compute_descriptor_write(set, slot : UInt32, res : ComputeResource, temp_buffers : Array(Buffer)) : V::WriteDescriptorSet
      case res
      when Bytes
        buf = allocate_buffer({res.size, 4}.max.to_u64, VK::BUFFER_USAGE_UNIFORM_BUFFER_BIT, host: true)
        copy_host(buf, res, write: true) unless res.empty?
        temp_buffers << buf
        V::WriteDescriptorSet.new(dst_set: set, dst_binding: slot, descriptor_type: VK::DESCRIPTOR_TYPE_UNIFORM_BUFFER,
          buffer_info: [V::DescriptorBufferInfo.new(buffer: buf.handle, range: buf.size)])
      when Buffer
        check_resource(res)
        V::WriteDescriptorSet.new(dst_set: set, dst_binding: slot, descriptor_type: VK::DESCRIPTOR_TYPE_STORAGE_BUFFER,
          buffer_info: [V::DescriptorBufferInfo.new(buffer: res.handle, range: res.size)])
      when StorageTexture
        check_resource(res.texture)
        info = V::DescriptorImageInfo.new(image_view: res.texture.view, image_layout: VK::IMAGE_LAYOUT_GENERAL)
        V::WriteDescriptorSet.new(dst_set: set, dst_binding: slot, descriptor_type: VK::DESCRIPTOR_TYPE_STORAGE_IMAGE,
          image_info: [info])
      when Texture
        check_resource(res)
        info = V::DescriptorImageInfo.new(sampler: nearest, image_view: res.view, image_layout: VK::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
        V::WriteDescriptorSet.new(dst_set: set, dst_binding: slot, descriptor_type: VK::DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
          image_info: [info])
      else
        raise Graphics::Error.new("Unsupported compute descriptor resource")
      end
    end

    private def compute_pipeline(shader : Graphics::ComputeShader, signature : Array(Tuple(Int32, Int32))) : Tuple(V::DescriptorSetLayout, V::PipelineLayout, V::Pipeline)
      key = {shader.name, shader.spirv.hash, signature}
      @compute_pipelines[key] ||= begin
        layout_bindings = signature.map do |(slot, dtype)|
          V::DescriptorSetLayoutBinding.new(binding: slot.to_u32, descriptor_type: dtype,
            descriptor_count: 1_u32, stage_flags: VK::SHADER_STAGE_COMPUTE_BIT)
        end
        set_layout = handle.create_descriptor_set_layout(V::DescriptorSetLayoutCreateInfo.new(bindings: layout_bindings))
        pipe_layout = handle.create_pipeline_layout(V::PipelineLayoutCreateInfo.new(set_layouts: [set_layout]))
        mod = shader_module(shader.spirv)
        stage = V::PipelineShaderStageCreateInfo.new(stage: VK::SHADER_STAGE_COMPUTE_BIT, module: mod, name: shader.name)
        info = V::ComputePipelineCreateInfo.new(stage: stage, layout: pipe_layout)
        pipeline = handle.create_compute_pipelines([info]).first
        {set_layout, pipe_layout, pipeline}
      end
    end

    # Uploads level 0 and, with *levels* > 1, fills the rest of the chain.
    def upload_texture(width : Int32, height : Int32, srgb : Bool, bytes : Bytes, levels = 1) : Texture
      check
      raise ArgumentError.new("Pixel extent mismatch") unless bytes.size.to_i64 == width.to_i64 * height * 4
      output = allocate_texture(width, height, srgb, target: false, levels: levels)
      begin
        staging = stage_levels(output, srgb, bytes)
        command(buffers: [staging]) do |cmd|
          image_barrier(cmd, output, VK::IMAGE_LAYOUT_UNDEFINED, VK::IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0_u32, VK::ACCESS_TRANSFER_WRITE_BIT, VK::PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK::PIPELINE_STAGE_TRANSFER_BIT)
          write_levels(cmd, output, srgb, staging)
        end
      rescue error
        output.close
        raise error
      end
      output
    end

    # Creates a texture in *format* (sRGB per *srgb* where the format has
    # an sRGB variant) and uploads each of *levels*, tightly packed rows of
    # texels or blocks, largest first.
    def upload_levels(format : Graphics::TextureFormat, srgb : Bool, width : Int32, height : Int32, levels : Array(Bytes)) : Texture
      check
      vk = Graphics::KTX2.vk_format(format, srgb ? Graphics::ColorSpace::SRGB : Graphics::ColorSpace::Linear)
      output = allocate_texture(width, height, srgb, target: false, levels: levels.size, format: vk)
      begin
        total = levels.sum(0_i64, &.size)
        staging = allocate_buffer(total.to_u64, VK::BUFFER_USAGE_TRANSFER_SRC_BIT, host: true)
        joined = Bytes.new(total)
        offset = 0
        copies = levels.map_with_index do |level, index|
          joined[offset, level.size].copy_from(level)
          copy = V::BufferImageCopy.new(buffer_offset: offset.to_u64,
            image_subresource: V::ImageSubresourceLayers.new(aspect_mask: VK::IMAGE_ASPECT_COLOR_BIT, mip_level: index.to_u32, layer_count: 1_u32),
            image_extent: V::Extent3D.new(width: {width >> index, 1}.max.to_u32, height: {height >> index, 1}.max.to_u32, depth: 1_u32))
          offset += level.size
          copy
        end
        copy_host(staging, joined, write: true)
        command(buffers: [staging]) do |cmd|
          image_barrier(cmd, output, VK::IMAGE_LAYOUT_UNDEFINED, VK::IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0_u32, VK::ACCESS_TRANSFER_WRITE_BIT, VK::PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK::PIPELINE_STAGE_TRANSFER_BIT)
          cmd.copy_buffer_to_image(staging.handle, output.handle, VK::IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, copies)
          image_barrier(cmd, output, VK::IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK::ACCESS_TRANSFER_WRITE_BIT, VK::ACCESS_SHADER_READ_BIT, VK::PIPELINE_STAGE_TRANSFER_BIT,
            VK::PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK::PIPELINE_STAGE_VERTEX_SHADER_BIT)
        end
        output
      rescue error
        staging.try(&.close)
        output.close
        raise error
      end
    end

    def dynamic_texture(width : Int32, height : Int32, srgb : Bool, levels = 1) : Texture
      check
      output = allocate_texture(width, height, srgb, target: false, levels: levels)
      command do |cmd|
        image_barrier(cmd, output, VK::IMAGE_LAYOUT_UNDEFINED, VK::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
          0_u32, VK::ACCESS_SHADER_READ_BIT, VK::PIPELINE_STAGE_TOP_OF_PIPE_BIT,
          VK::PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK::PIPELINE_STAGE_VERTEX_SHADER_BIT)
      end
      output
    end

    def copy_dynamic(texture : Texture, srgb : Bool) : Texture
      check_resource(texture)
      raise Graphics::Error.new("Texture copy during a render pass") if @active
      output = allocate_texture(texture.width, texture.height, srgb, target: false)
      shader = VK::PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK::PIPELINE_STAGE_VERTEX_SHADER_BIT
      transfer = VK::PIPELINE_STAGE_TRANSFER_BIT
      read = VK::IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
      write = VK::IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
      sample = VK::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
      command do |cmd|
        image_barrier(cmd, texture, sample, read, VK::ACCESS_SHADER_READ_BIT, VK::ACCESS_TRANSFER_READ_BIT, shader, transfer)
        image_barrier(cmd, output, VK::IMAGE_LAYOUT_UNDEFINED, write, 0_u32, VK::ACCESS_TRANSFER_WRITE_BIT, VK::PIPELINE_STAGE_TOP_OF_PIPE_BIT, transfer)
        region = image_copy(texture)
        copy = V::ImageCopy.new(src_subresource: region.image_subresource, dst_subresource: region.image_subresource, extent: region.image_extent)
        cmd.copy_image(texture.handle, read, output.handle, write, [copy])
        image_barrier(cmd, texture, read, sample, VK::ACCESS_TRANSFER_READ_BIT, VK::ACCESS_SHADER_READ_BIT, transfer, shader)
        image_barrier(cmd, output, write, sample, VK::ACCESS_TRANSFER_WRITE_BIT, VK::ACCESS_SHADER_READ_BIT, transfer, shader)
      end
      output
    end

    def update_texture(texture : Texture, bytes : Bytes, x : Int32, y : Int32, width : Int32, height : Int32, srgb = false) : Nil
      check_resource(texture)
      raise Graphics::Error.new("Texture update during a render pass") if @active
      if texture.levels > 1
        # Mipmapped textures are replaced whole and regenerate their chain.
        unless x == 0 && y == 0 && width == texture.width && height == texture.height
          raise ArgumentError.new("Mipmapped textures update their whole extent")
        end
        staging = stage_levels(texture, srgb, bytes)
        command(buffers: [staging]) do |cmd|
          image_barrier(cmd, texture, VK::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK::IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK::ACCESS_SHADER_READ_BIT, VK::ACCESS_TRANSFER_WRITE_BIT, VK::PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK::PIPELINE_STAGE_VERTEX_SHADER_BIT, VK::PIPELINE_STAGE_TRANSFER_BIT)
          write_levels(cmd, texture, srgb, staging)
        end
        return
      end
      staging = allocate_buffer(bytes.size.to_u64, VK::BUFFER_USAGE_TRANSFER_SRC_BIT, host: true)
      copy_host(staging, bytes, write: true)
      shader = VK::PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK::PIPELINE_STAGE_VERTEX_SHADER_BIT
      command(buffers: [staging]) do |cmd|
        image_barrier(cmd, texture, VK::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK::IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
          VK::ACCESS_SHADER_READ_BIT, VK::ACCESS_TRANSFER_WRITE_BIT, shader, VK::PIPELINE_STAGE_TRANSFER_BIT)
        cmd.copy_buffer_to_image(staging.handle, texture.handle, VK::IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, [image_copy(x, y, width, height)])
        image_barrier(cmd, texture, VK::IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
          VK::ACCESS_TRANSFER_WRITE_BIT, VK::ACCESS_SHADER_READ_BIT, VK::PIPELINE_STAGE_TRANSFER_BIT, shader)
      end
    end

    # Starts a 2D render pass into *destination* or a new texture. With a
    # *label*, the pass is timed under that name (see `#timer`).
    def begin_render(width : Int32, height : Int32, destination : Texture? = nil, *, format = Graphics::ColorFormat::RGBA8,
                     label : String? = nil) : Texture
      check
      raise Graphics::Error.new("Render already active") if @active
      if destination
        check_resource(destination)
        raise ArgumentError.new("Render destination extent mismatch") unless destination.width == width && destination.height == height
      end
      render_pass = pass_2d(format)
      output = destination || allocate_texture(width, height, false, target: true, format: Device.vk_color_format(format))
      framebuffer = handle.create_framebuffer(V::FramebufferCreateInfo.new(render_pass: render_pass, attachments: [output.view], width: width.to_u32, height: height.to_u32, layers: 1_u32))
      cmd = start_command
      @active, @active_output, @framebuffer, @active_format = cmd, output, framebuffer, format
      start_timed_2d(cmd, label) if label
      area = V::Rect2D.new(extent: V::Extent2D.new(width: width.to_u32, height: height.to_u32))
      cmd.begin_render_pass(V::RenderPassBeginInfo.new(render_pass: render_pass, framebuffer: framebuffer, render_area: area, clear_values: [V::ClearValue.new]), VK::SUBPASS_CONTENTS_INLINE)
      cmd.bind_pipeline(VK::PIPELINE_BIND_POINT_GRAPHICS, pipeline_2d(format, Graphics::Draw2DFragment::Draw, Graphics::DirectBlend::SourceOver))
      cmd.set_viewport(0_u32, [V::Viewport.new(width: width.to_f32, height: height.to_f32, max_depth: 1_f32)])
      cmd.set_scissor(0_u32, [area])
      reset_2d_bindings
      @bound_pipeline_2d = {Graphics::Draw2DFragment::Draw, Graphics::DirectBlend::SourceOver}
      output
    rescue error
      abort_render
      raise error
    end

    def set_scissor(left : Int32, top : Int32, right : Int32, bottom : Int32) : Nil
      check
      cmd = @active || raise Graphics::Error.new("No active render pass")
      output = @active_output || raise Graphics::Error.new("No active render pass")
      x0 = left.clamp(0, output.width)
      y0 = top.clamp(0, output.height)
      x1 = right.clamp(x0, output.width)
      y1 = bottom.clamp(y0, output.height)
      rect = V::Rect2D.new(offset: V::Offset2D.new(x: x0, y: y0), extent: V::Extent2D.new(width: (x1 - x0).to_u32, height: (y1 - y0).to_u32))
      cmd.set_scissor(0_u32, [rect])
    end

    # Encodes one 2D draw. *uniforms* is the packed
    # `Graphics::Shaders::Draw2D::Draw2D` block (`Graphics::Draw2DUniforms`),
    # *fragment* the stage that draws it (`Graphics::Draw2DFragment.for`) and
    # *params* that stage's parameter block (`Graphics::Draw2DUniforms#params`;
    # empty for a stage without one, which leaves its binding unwritten).
    def draw(positions : Buffer, uvs : Buffer, indices : Buffer, count : UInt32, texture : Texture, uniforms : Bytes, sampler : Graphics::Sampler, mask : Texture? = nil, *, vertex_tint : Texture, blend = Graphics::DirectBlend::SourceOver,
             fragment : Graphics::Draw2DStage = Graphics::Draw2DFragment::Draw, params : Bytes = Bytes.empty, aux : Texture? = nil, default_params : Bool = false)
      check
      cmd = @active || raise Graphics::Error.new("No active render pass")
      raise ArgumentError.new("Expected a #{Graphics::Shaders::Draw2D::Draw2D::SIZE}-byte Draw2D block") unless uniforms.size == Graphics::Shaders::Draw2D::Draw2D::SIZE
      check_resource(positions)
      check_resource(uvs)
      check_resource(indices)
      check_resource(texture)
      check_resource(mask) if mask
      check_resource(aux) if aux
      raise ArgumentError.new("Cannot sample the active render target") if @active_output.try(&.same?(texture))
      set = allocate_2d_descriptor_set
      writes = build_2d_descriptor_writes(set, texture, sampler, mask, vertex_tint, aux, uniforms, params, default_params)
      pipeline_key = {fragment, blend}
      unless pipeline_key == @bound_pipeline_2d
        cmd.bind_pipeline(VK::PIPELINE_BIND_POINT_GRAPHICS, pipeline_2d(@active_format, fragment, blend))
        @bound_pipeline_2d = pipeline_key
      end
      handle.update_descriptor_sets(writes, [] of V::CopyDescriptorSet)
      cmd.bind_descriptor_sets(VK::PIPELINE_BIND_POINT_GRAPHICS, layout, 0_u32, [set], [] of UInt32)
      bind_2d_geometry(cmd, positions, uvs, indices)
      cmd.draw_indexed(count, 1_u32, 0_u32, 0, 0_u32)
    end

    private def allocate_2d_descriptor_set : V::DescriptorSet
      if @descriptors.empty? || @descriptor_used == 256
        size = V::DescriptorPoolSize.new(type: VK::DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, descriptor_count: 1024_u32)
        @descriptors << handle.create_descriptor_pool(V::DescriptorPoolCreateInfo.new(max_sets: 256_u32, pool_sizes: [size, V::DescriptorPoolSize.new(type: VK::DESCRIPTOR_TYPE_UNIFORM_BUFFER, descriptor_count: 512_u32)]))
        @descriptor_used = 0
      end
      set = handle.allocate_descriptor_sets(V::DescriptorSetAllocateInfo.new(descriptor_pool: @descriptors.last, set_layouts: [bindings])).first
      @descriptor_used += 1
      set
    end

    private def build_2d_descriptor_writes(set : V::DescriptorSet, texture : Texture, sampler : Graphics::Sampler,
                                           mask : Texture?, vertex_tint : Texture, aux : Texture?, uniforms : Bytes,
                                           params : Bytes, default_params : Bool) : Array(V::WriteDescriptorSet)
      image = V::DescriptorImageInfo.new(sampler: sampler_2d(sampler), image_view: texture.view, image_layout: VK::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
      write = V::WriteDescriptorSet.new(dst_set: set, descriptor_type: VK::DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, image_info: [image])
      coverage = V::DescriptorImageInfo.new(sampler: self.linear, image_view: (mask || texture).view, image_layout: VK::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
      mask_write = V::WriteDescriptorSet.new(dst_set: set, dst_binding: 1_u32, descriptor_type: VK::DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, image_info: [coverage])
      draw_buf, draw_offset = stage_uniform_2d(uniforms)
      block_write = V::WriteDescriptorSet.new(dst_set: set, dst_binding: 2_u32, descriptor_type: VK::DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        buffer_info: [V::DescriptorBufferInfo.new(buffer: draw_buf, offset: draw_offset, range: uniforms.size.to_u64)])
      tint_info = V::DescriptorImageInfo.new(sampler: nearest, image_view: vertex_tint.view, image_layout: VK::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
      tint_write = V::WriteDescriptorSet.new(dst_set: set, dst_binding: 3_u32, descriptor_type: VK::DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, image_info: [tint_info])
      aux_info = V::DescriptorImageInfo.new(sampler: nearest, image_view: (aux || texture).view, image_layout: VK::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
      aux_write = V::WriteDescriptorSet.new(dst_set: set, dst_binding: AUX_BINDING_2D, descriptor_type: VK::DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, image_info: [aux_info])
      writes = [write, mask_write, block_write, tint_write, aux_write]
      unless params.empty?
        params_buf, params_offset = default_params ? {default_paint_buffer_2d.handle, 0_u64} : stage_uniform_2d(params)
        writes << V::WriteDescriptorSet.new(dst_set: set, dst_binding: PARAMS_BINDING_2D, descriptor_type: VK::DESCRIPTOR_TYPE_UNIFORM_BUFFER,
          buffer_info: [V::DescriptorBufferInfo.new(buffer: params_buf, offset: params_offset, range: params.size.to_u64)])
      end
      writes
    end

    private def bind_2d_geometry(cmd : V::CommandBuffer, positions : Buffer, uvs : Buffer, indices : Buffer) : Nil
      unless positions.same?(@bound_positions_2d) && uvs.same?(@bound_uvs_2d)
        cmd.bind_vertex_buffers(0_u32, [positions.handle, uvs.handle], [0_u64, 0_u64])
        @bound_positions_2d = positions
        @bound_uvs_2d = uvs
      end
      unless indices.same?(@bound_indices_2d)
        cmd.bind_index_buffer(indices.handle, 0_u64, VK::INDEX_TYPE_UINT32)
        @bound_indices_2d = indices
      end
    end

    private def reset_2d_bindings : Nil
      @bound_pipeline_2d = nil
      @bound_positions_2d = nil
      @bound_uvs_2d = nil
      @bound_indices_2d = nil
    end

    private def stage_uniform_2d(bytes : Bytes) : Tuple(V::Buffer, UInt64)
      align = {@properties.limits.min_uniform_buffer_offset_alignment, 16_u64}.max
      aligned_size = ((bytes.size.to_u64 + align - 1) // align) * align
      slab = @uniform_slab_2d
      mapping = @uniform_slab_map_2d
      if slab.nil? || mapping.nil? || @uniform_slab_pos_2d + aligned_size > slab.size
        close_uniform_slab_2d
        slab_size = {UNIFORM_SLAB_SIZE, aligned_size}.max
        slab = allocate_buffer(slab_size, VK::BUFFER_USAGE_UNIFORM_BUFFER_BIT, host: true)
        @staging_2d << slab
        @uniform_slab_2d = slab
        mapping = handle.map_memory(slab.memory, slab_size.to_i32)
        @uniform_slab_map_2d = mapping
        @uniform_slab_pos_2d = 0_u64
      end
      offset = @uniform_slab_pos_2d
      mapping.write(bytes, offset.to_i32)
      @uniform_slab_pos_2d = offset + aligned_size
      {slab.handle, offset}
    end

    private def close_uniform_slab_2d : Nil
      @uniform_slab_map_2d.try(&.close)
      @uniform_slab_map_2d = nil
      @uniform_slab_2d = nil
      @uniform_slab_pos_2d = 0_u64
    end

    private def default_paint_buffer_2d : Buffer
      @default_paint_2d ||= begin
        zeros = Bytes.new(Graphics::Shaders::Draw2D::Draw2DPaint::SIZE, 0_u8)
        buffer = allocate_buffer(zeros.size.to_u64, VK::BUFFER_USAGE_UNIFORM_BUFFER_BIT, host: true)
        copy_host(buffer, zeros, write: true)
        buffer
      end
    end

    def end_render
      check
      cmd = @active || raise Graphics::Error.new("No active render pass")
      cmd.end_render_pass
      finish_timed_2d(cmd)
      close_uniform_slab_2d
      raw = [] of V::Resource
      if fb = @framebuffer
        raw << fb.as(V::Resource)
      end
      @descriptors.each { |pool| raw << pool.as(V::Resource) }
      buffers = @staging_2d.dup
      @staging_2d.clear
      @descriptors.clear
      @framebuffer = nil
      complete(cmd, buffers: buffers, raw: raw)
    ensure
      abort_render
    end

    def abort_render
      check
      close_uniform_slab_2d
      reset_2d_bindings
      @active = nil
      @framebuffer = nil
      @descriptors.clear
      @staging_2d.each(&.close)
      @staging_2d.clear
      @descriptor_used = 0
      @active_output = nil
      @timed_2d = nil
    end

    # The label and first query of the active 2D pass when it is timed.
    @timed_2d : Tuple(String, Int32)?

    private def start_timed_2d(cmd : V::CommandBuffer, label : String) : Nil
      timer = self.timer
      first = timer.reserve(cmd, 2) || return
      timer.stamp(cmd, first)
      @timed_2d = {label, first}
    end

    private def finish_timed_2d(cmd : V::CommandBuffer) : Nil
      label, first = @timed_2d || return
      timer = self.timer
      timer.stamp(cmd, first + 1)
      timer.add(label, [{first, first + 1}])
    end

    def readback(texture : Texture) : Bytes
      check_resource(texture)
      raise Graphics::Error.new("Readback during a render pass") if @active
      bytes = Bytes.new(texture.width * texture.height * 4)
      staging = allocate_buffer(bytes.size.to_u64, VK::BUFFER_USAGE_TRANSFER_DST_BIT, host: true)
      command(wait: true) do |cmd|
        image_barrier(cmd, texture, VK::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK::IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK::ACCESS_SHADER_READ_BIT, VK::ACCESS_TRANSFER_READ_BIT, VK::PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK::PIPELINE_STAGE_VERTEX_SHADER_BIT, VK::PIPELINE_STAGE_TRANSFER_BIT)
        cmd.copy_image_to_buffer(texture.handle, VK::IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, staging.handle, [image_copy(texture)])
        image_barrier(cmd, texture, VK::IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK::ACCESS_TRANSFER_READ_BIT, VK::ACCESS_SHADER_READ_BIT, VK::PIPELINE_STAGE_TRANSFER_BIT, VK::PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK::PIPELINE_STAGE_VERTEX_SHADER_BIT)
      end
      copy_host(staging, bytes, write: false)
      staging.close
      bytes
    end

    def collect
      check
      settle_submits
      queue.poll
      # Destroy wrappers whose finalizers deferred to this owner thread only
      # once no submitted command buffer can still reference them.
      ::Vulkan.run_deferred_releases if @pending_submits.empty?
    end

    def close
      return if closed?
      check
      wait_pending_submits if @handle
      @handle.try(&.wait_idle)
      @free_fences.each(&.release)
      @free_fences.clear
      abort_render
      @default_paint_2d.try(&.release_now)
      @default_paint_2d = nil
      close_surface
      close_3d
      stop_timing
      # Drop ownership; native wrappers order destruction through parent references.
      @pipelines.clear
      @compute_pipelines.clear
      @passes.clear
      @layout = nil
      @bindings = nil
      @pass = nil
      @nearest = nil
      @linear = nil
      @samplers_2d.clear
      @pool = nil
      @queue = nil
      @handle = nil
      @physical = nil
      # Surface lifetime must end before its host window is destroyed.
      @surface.try(&.release)
      @surface = nil
      @instance = nil
      @closed = true
      # The device is idle and unowned: wrappers collected from now on may
      # release on whichever thread finalizes them.
      ::Vulkan.retire_deferred_releases
    end

    private def check
      raise Graphics::ClosedError.new("Vulkan device is closed") if closed?
      raise Graphics::Error.new("Vulkan device used outside owner thread") unless Thread.current == @owner
    end

    private def check_resource(resource : Resource)
      check
      raise Graphics::IncompatibleDevice.new("Resource belongs to another or closed Vulkan device") unless resource.device.same?(self) && !resource.closed?
    end

    private def memory_type(bits : UInt32, flags : UInt32) : UInt32
      @memory.memory_type_count.times do |i|
        return i if bits & (1_u32 << i) != 0 && @memory.memory_types[i].property_flags & flags == flags
      end
      raise Graphics::BackendError.new("Required Vulkan memory type unavailable")
    end

    private def allocate_memory(req : V::MemoryRequirements, flags : UInt32) : V::DeviceMemory
      handle.allocate_memory(V::MemoryAllocateInfo.new(allocation_size: req.size, memory_type_index: memory_type(req.memory_type_bits, flags)))
    end

    private def allocate_buffer(size : UInt64, usage : UInt32, host = false) : Buffer
      raise ArgumentError.new("Buffer extent must be positive") if size == 0
      buffer = handle.create_buffer(V::BufferCreateInfo.new(size: size, usage: usage, sharing_mode: VK::SHARING_MODE_EXCLUSIVE))
      flags = host ? VK::MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK::MEMORY_PROPERTY_HOST_COHERENT_BIT : VK::MEMORY_PROPERTY_DEVICE_LOCAL_BIT
      memory = allocate_memory(handle.get_buffer_memory_requirements(buffer), flags)
      handle.bind_buffer_memory(buffer, memory, 0_u64)
      Buffer.new(self, buffer, memory, size)
    end

    private def allocate_texture(width : Int32, height : Int32, srgb : Bool, target : Bool, *, hdr = false, levels = 1, format : Int32? = nil, storage = false) : Texture
      maximum = ::Math.min(16384_u32, @properties.limits.max_image_dimension2_d)
      raise ArgumentError.new("Texture extent exceeds Vulkan device/profile limit") if width <= 0 || height <= 0 || width.to_u32 > maximum || height.to_u32 > maximum
      precomputed = !format.nil?
      format ||= hdr ? VK::FORMAT_R16G16B16A16_SFLOAT : srgb ? VK::FORMAT_R8G8B8A8_SRGB : VK::FORMAT_R8G8B8A8_UNORM
      usage = VK::IMAGE_USAGE_SAMPLED_BIT | VK::IMAGE_USAGE_TRANSFER_DST_BIT
      usage |= VK::IMAGE_USAGE_TRANSFER_SRC_BIT unless precomputed && !target
      usage |= VK::IMAGE_USAGE_COLOR_ATTACHMENT_BIT if target
      usage |= VK::IMAGE_USAGE_STORAGE_BIT if storage
      image = handle.create_image(V::ImageCreateInfo.new(image_type: VK::IMAGE_TYPE_2D, format: format,
        extent: V::Extent3D.new(width: width.to_u32, height: height.to_u32, depth: 1_u32), mip_levels: levels.to_u32, array_layers: 1_u32,
        samples: VK::SAMPLE_COUNT_1_BIT, tiling: VK::IMAGE_TILING_OPTIMAL, usage: usage, sharing_mode: VK::SHARING_MODE_EXCLUSIVE, initial_layout: VK::IMAGE_LAYOUT_UNDEFINED))
      memory = allocate_memory(handle.get_image_memory_requirements(image), VK::MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
      handle.bind_image_memory(image, memory, 0_u64)
      view = handle.create_image_view(V::ImageViewCreateInfo.new(image: image, view_type: VK::IMAGE_VIEW_TYPE_2D, format: format, subresource_range: color_range(levels)))
      Texture.new(self, image, view, memory, width, height, levels)
    end

    private def color_range(levels = 1, base = 0)
      V::ImageSubresourceRange.new(aspect_mask: VK::IMAGE_ASPECT_COLOR_BIT, base_mip_level: base.to_u32, level_count: levels.to_u32, layer_count: 1_u32)
    end

    # Staging for a whole-image upload of *texture*: level 0 alone when the
    # GPU blits the chain, otherwise every level built by `Graphics::MipChain`.
    private def stage_levels(texture : Texture, srgb : Bool, bytes : Bytes) : Buffer
      levels = [bytes]
      levels.concat(Graphics::MipChain.generate(bytes, texture.width, texture.height, srgb)) if texture.levels > 1 && !blit_mipmaps?(srgb)
      staging = allocate_buffer(levels.sum(&.size).to_u64, VK::BUFFER_USAGE_TRANSFER_SRC_BIT, host: true)
      mapping = handle.map_memory(staging.memory, levels.sum(&.size))
      begin
        joined = Bytes.new(levels.sum(&.size))
        offset = 0
        levels.each { |level| joined[offset, level.size].copy_from(level); offset += level.size }
        mapping.write(joined)
      ensure
        mapping.close
      end
      staging
    end

    private def blit_mipmaps?(srgb : Bool) : Bool
      !cpu_mipmaps && @blit_mipmaps[srgb ? 1 : 0]
    end

    # Records the copy of *staging* (from `stage_levels`) into *texture*,
    # whose levels are all in TRANSFER_DST_OPTIMAL, then generates any
    # missing levels with a blit chain and leaves every level
    # SHADER_READ_ONLY_OPTIMAL.
    private def write_levels(cmd, texture : Texture, srgb : Bool, staging : Buffer) : Nil
      shader = VK::PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK::PIPELINE_STAGE_VERTEX_SHADER_BIT
      transfer = VK::PIPELINE_STAGE_TRANSFER_BIT
      dst = VK::IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
      src = VK::IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
      read = VK::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
      if texture.levels == 1 || !blit_mipmaps?(srgb)
        offset = 0_u64
        copies = Array(V::BufferImageCopy).new(texture.levels) do |level|
          w, h = {texture.width >> level, 1}.max, {texture.height >> level, 1}.max
          copy = V::BufferImageCopy.new(buffer_offset: offset,
            image_subresource: V::ImageSubresourceLayers.new(aspect_mask: VK::IMAGE_ASPECT_COLOR_BIT, mip_level: level.to_u32, layer_count: 1_u32),
            image_extent: V::Extent3D.new(width: w.to_u32, height: h.to_u32, depth: 1_u32))
          offset += (w * h * 4).to_u64
          copy
        end
        cmd.copy_buffer_to_image(staging.handle, texture.handle, dst, copies)
        image_barrier(cmd, texture, dst, read, VK::ACCESS_TRANSFER_WRITE_BIT, VK::ACCESS_SHADER_READ_BIT, transfer, shader)
        return
      end
      cmd.copy_buffer_to_image(staging.handle, texture.handle, dst, [image_copy(texture)])
      (1...texture.levels).each do |level|
        # Level - 1 is complete: read it, then hand it to the shaders.
        level_barrier(cmd, texture, level - 1, dst, src, VK::ACCESS_TRANSFER_WRITE_BIT, VK::ACCESS_TRANSFER_READ_BIT, transfer, transfer)
        sw, sh = {texture.width >> (level - 1), 1}.max, {texture.height >> (level - 1), 1}.max
        dw, dh = {texture.width >> level, 1}.max, {texture.height >> level, 1}.max
        blit = V::ImageBlit.new(
          src_subresource: V::ImageSubresourceLayers.new(aspect_mask: VK::IMAGE_ASPECT_COLOR_BIT, mip_level: (level - 1).to_u32, layer_count: 1_u32),
          src_offsets: [V::Offset3D.new, V::Offset3D.new(x: sw, y: sh, z: 1)],
          dst_subresource: V::ImageSubresourceLayers.new(aspect_mask: VK::IMAGE_ASPECT_COLOR_BIT, mip_level: level.to_u32, layer_count: 1_u32),
          dst_offsets: [V::Offset3D.new, V::Offset3D.new(x: dw, y: dh, z: 1)])
        # Linear blits of sRGB images decode, filter and re-encode.
        cmd.blit_image(texture.handle, src, texture.handle, dst, [blit], VK::FILTER_LINEAR)
        level_barrier(cmd, texture, level - 1, src, read, VK::ACCESS_TRANSFER_READ_BIT, VK::ACCESS_SHADER_READ_BIT, transfer, shader)
      end
      level_barrier(cmd, texture, texture.levels - 1, dst, read, VK::ACCESS_TRANSFER_WRITE_BIT, VK::ACCESS_SHADER_READ_BIT, transfer, shader)
    end

    private def level_barrier(cmd, texture, level, old, next_layout, src, dst, src_stage, dst_stage)
      barrier = V::ImageMemoryBarrier.new(src_access_mask: src, dst_access_mask: dst, old_layout: old, new_layout: next_layout,
        src_queue_family_index: VK::QUEUE_FAMILY_IGNORED, dst_queue_family_index: VK::QUEUE_FAMILY_IGNORED, image: texture.handle, subresource_range: color_range(1, level))
      cmd.pipeline_barrier(src_stage, dst_stage, 0_u32, [] of V::MemoryBarrier, [] of V::BufferMemoryBarrier, [barrier])
    end

    # Clamp-to-edge sampler for 2D draws. Mip levels and anisotropy only
    # apply when the caller passes them for a mipmapped texture.
    private def sampler_2d(settings : Graphics::Sampler) : V::Sampler
      return settings.filter.linear? ? linear : nearest if settings.mip.none? && settings.anisotropy == 1
      @samplers_2d[settings] ||= begin
        filter = settings.filter.linear? ? VK::FILTER_LINEAR : VK::FILTER_NEAREST
        anisotropy = settings.anisotropy.to_f32.clamp(1_f32, @max_anisotropy)
        handle.create_sampler(V::SamplerCreateInfo.new(min_filter: filter, mag_filter: filter, mipmap_mode: mipmap_mode(settings.mip),
          address_mode_u: VK::SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, address_mode_v: VK::SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, address_mode_w: VK::SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
          anisotropy_enable: anisotropy > 1 ? 1_u32 : 0_u32, max_anisotropy: anisotropy, max_lod: settings.mip.none? ? 0_f32 : Graphics::Sampler3D::MAX_LOD))
      end
    end

    private def mipmap_mode(mip : Graphics::MipFilter) : Int32
      mip.linear? ? VK::SAMPLER_MIPMAP_MODE_LINEAR : VK::SAMPLER_MIPMAP_MODE_NEAREST
    end

    private def image_copy(texture : Texture)
      image_copy(0, 0, texture.width, texture.height)
    end

    private def image_copy(x : Int32, y : Int32, width : Int32, height : Int32)
      V::BufferImageCopy.new(image_subresource: V::ImageSubresourceLayers.new(aspect_mask: VK::IMAGE_ASPECT_COLOR_BIT, layer_count: 1_u32),
        image_offset: V::Offset3D.new(x: x, y: y), image_extent: V::Extent3D.new(width: width.to_u32, height: height.to_u32, depth: 1_u32))
    end

    private def start_command : V::CommandBuffer
      cmd = handle.allocate_command_buffers(V::CommandBufferAllocateInfo.new(command_pool: pool, level: VK::COMMAND_BUFFER_LEVEL_PRIMARY, command_buffer_count: 1_u32)).first
      cmd.begin_recording(V::CommandBufferBeginInfo.new(flags: VK::COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT))
      cmd
    end

    private def command(*, wait : Bool = false, buffers : Array(Buffer) = [] of Buffer, raw : Array(V::Resource) = [] of V::Resource, &)
      cmd = start_command
      yield cmd
      complete(cmd, wait: wait, buffers: buffers, raw: raw)
    end

    private def complete(cmd : V::CommandBuffer, *, wait : Bool = false,
                         buffers : Array(Buffer) = [] of Buffer, raw : Array(V::Resource) = [] of V::Resource) : Nil
      cmd.end_recording
      fence = acquire_fence
      queue.submit([V::SubmitInfo.new(command_buffers: [cmd])], fence)
      @pending_submits << PendingSubmit.new(fence, buffers, raw)
      if wait
        wait_pending_submits
      else
        while @pending_submits.size > MAX_IN_FLIGHT
          finish_submit(@pending_submits.shift, wait: true)
        end
        settle_submits
      end
    end

    private def acquire_fence : V::Fence
      if fence = @free_fences.pop?
        handle.reset_fences([fence])
        return fence
      end
      handle.create_fence(V::FenceCreateInfo.new)
    end

    private def settle_submits : Nil
      while submit = @pending_submits.first?
        break unless handle.get_fence_status(submit.fence) == VK::SUCCESS
        @pending_submits.shift
        release_submit(submit)
      end
      queue.poll
    end

    private def wait_pending_submits : Nil
      while submit = @pending_submits.shift?
        finish_submit(submit, wait: true)
      end
      queue.poll
    end

    private def finish_submit(submit : PendingSubmit, *, wait : Bool) : Nil
      if wait
        handle.wait_for_fences([submit.fence], VK::TRUE, UInt64::MAX)
      end
      release_submit(submit)
    end

    # :nodoc:
    # Retires native Vulkan resources after the newest in-flight submit
    # completes, or releases them immediately when the queue is idle.
    def retire(*resources : V::Resource) : Nil
      if submit = @pending_submits.last?
        resources.each { |res| submit.raw << res }
      else
        resources.each(&.release)
      end
    end

    private def release_submit(submit : PendingSubmit) : Nil
      submit.buffers.each(&.release_now)
      submit.raw.each(&.release)
      @free_fences << submit.fence
    end

    private def image_barrier(cmd, texture, old, next_layout, src, dst, src_stage, dst_stage)
      barrier = V::ImageMemoryBarrier.new(src_access_mask: src, dst_access_mask: dst, old_layout: old, new_layout: next_layout,
        src_queue_family_index: VK::QUEUE_FAMILY_IGNORED, dst_queue_family_index: VK::QUEUE_FAMILY_IGNORED, image: texture.handle, subresource_range: color_range(texture.levels))
      cmd.pipeline_barrier(src_stage, dst_stage, 0_u32, [] of V::MemoryBarrier, [] of V::BufferMemoryBarrier, [barrier])
    end

    private def copy_host(buffer : Buffer, bytes : Bytes, write : Bool)
      mapping = handle.map_memory(buffer.memory, bytes.size)
      write ? mapping.write(bytes) : bytes.copy_from(mapping.read)
    ensure
      mapping.try(&.close)
    end
  end
end
