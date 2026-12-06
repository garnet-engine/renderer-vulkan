module Garnet::Vulkan::Execution
  # :nodoc:
  lib LibDepthResolve3D
    # `VkSubpassDescriptionDepthStencilResolve` (Vulkan 1.2), which vulkan.cr does not wrap.
    struct SubpassDescriptionDepthStencilResolve
      s_type : VK::StructureType
      p_next : Void*
      depth_resolve_mode : VK::ResolveModeFlagBits
      stencil_resolve_mode : VK::ResolveModeFlagBits
      p_depth_stencil_resolve_attachment : VK::AttachmentReference2*
    end
  end

  # Chained onto a `V::SubpassDescription2`, resolves the subpass's
  # multisampled depth into *attachment* by taking sample 0 (the one mode
  # every device with depth resolve supports).
  class DepthResolve3D < V::Record
    @native = LibDepthResolve3D::SubpassDescriptionDepthStencilResolve.new
    property attachment : V::AttachmentReference2 = V::AttachmentReference2.new

    def initialize(**fields : **T) forall T
      super(**fields)
    end

    def to_unsafe : LibDepthResolve3D::SubpassDescriptionDepthStencilResolve*
      @native.s_type = VK::STRUCTURE_TYPE_SUBPASS_DESCRIPTION_DEPTH_STENCIL_RESOLVE
      @native.p_next = Pointer(Void).null
      @native.depth_resolve_mode = VK::RESOLVE_MODE_SAMPLE_ZERO_BIT
      @native.stencil_resolve_mode = VK::RESOLVE_MODE_NONE
      @native.p_depth_stencil_resolve_attachment = attachment.to_unsafe
      pointerof(@native)
    end

    # :nodoc:
    def read_native(native = @native, owner : V::Resource? = nil) : self
      self
    end

    # :nodoc:
    def resources : Array(V::Resource)
      [] of V::Resource
    end
  end

  class Device
    # Render passes and pipelines are keyed by color format and sample count.
    @passes_3d = {} of Tuple(Graphics::ColorFormat, Int32) => V::RenderPass
    @layout_3d : V::PipelineLayout?
    @bindings_3d : V::DescriptorSetLayout?
    @depth_3d : Texture?
    @scene_depth_3d : Texture?
    # Mesh pipelines by format, program, alpha mode, depth write, double
    # sidedness, flipped culling, sample count and debug mode (`DebugMode3D`).
    @pipelines_3d = {} of PipelineKey3D => V::Pipeline
    @samplers_3d = {} of Graphics::Sampler3D => V::Sampler
    @zero_vertices_3d : Buffer?
    # Render passes of a frame with edge lines, by format and phase (see `#render_3d`).
    @edge_passes_3d = {} of Tuple(Graphics::ColorFormat, Int32, Int32) => V::RenderPass
    @edge_bindings_3d : V::DescriptorSetLayout?
    @edge_layout_3d : V::PipelineLayout?
    @edge_pipelines_3d = {} of Tuple(Graphics::ColorFormat, Int32) => V::Pipeline
    @ssao_3d : Texture?
    @ssao_raw_pass_3d : V::RenderPass?
    @ssao_raw_pipeline_3d : V::Pipeline?
    @ssao_blur_bindings_3d : V::DescriptorSetLayout?
    @ssao_blur_layout_3d : V::PipelineLayout?
    @ssao_blur_pipelines_3d = {} of Tuple(Graphics::ColorFormat, Int32) => V::Pipeline
    # Multisampled color and depth attachments, and the extent, sample count
    # and format they were made for.
    @msaa_color_3d : Texture?
    @msaa_depth_3d : Texture?
    @msaa_key_3d : Tuple(Int32, Int32, Int32, Graphics::ColorFormat)?
    # Whether render passes can resolve depth (Vulkan 1.2), which multisampled
    # frames need when SSAO, edge lines or materials read depth.
    @depth_resolve_3d = false
    # Whether the device rasterizes polygons as lines (`fillModeNonSolid`),
    # which the wireframe debug view uses; without it, wireframe draws solid.
    getter? wireframe_3d = false

    private alias PipelineKey3D = Tuple(Graphics::ColorFormat, Graphics::Vertex3D?, Graphics::Fragment3D?, Graphics::Alpha3D, Bool, Bool, Bool, Int32, DebugMode3D)

    # How the mesh pipelines of a debug view differ from the lit ones.
    enum DebugMode3D
      # The material's own state.
      None
      # Triangles rasterized as lines.
      Wireframe
      # Additive (ONE, ONE) blending with no depth test or writes.
      Overdraw

      def self.for(view : Graphics::DebugView3D) : self
        case view
        when .wireframe? then Wireframe
        when .overdraw?  then Overdraw
        else                  None
        end
      end
    end

    # Bytes per vertex of each stream, by attribute location: position, UV,
    # normal, joint indices, joint weights, color, UV sets 1-3, and tangent (location 9).
    VERTEX_STRIDES_3D = {12_u32, 8_u32, 12_u32, 16_u32, 16_u32, 16_u32, 8_u32, 8_u32, 8_u32, 16_u32}
    VERTEX_FORMATS_3D = {VK::FORMAT_R32G32B32_SFLOAT, VK::FORMAT_R32G32_SFLOAT, VK::FORMAT_R32G32B32_SFLOAT,
                         VK::FORMAT_R32G32B32A32_SFLOAT, VK::FORMAT_R32G32B32A32_SFLOAT, VK::FORMAT_R32G32B32A32_SFLOAT,
                         VK::FORMAT_R32G32_SFLOAT, VK::FORMAT_R32G32_SFLOAT, VK::FORMAT_R32G32_SFLOAT,
                         VK::FORMAT_R32G32B32A32_SFLOAT}
    PARAMETER_BINDING_3D = 9_u32
    PHYSICAL_MAPS_3D     = {"metallicRoughnessMap", "normalMap", "occlusionMap", "emissiveMap"}
    # Every texture binding the 3D programs declare, from the generated
    # interface, so a texture graphics adds gets a slot in the layout.
    IMAGE_BINDINGS_3D = Graphics::Shaders::Mesh3D::HLSL_REGISTERS.compact_map do |(name, kind, _, _)|
      Graphics::Shaders::Mesh3D::BINDINGS[name].to_u32 if kind == :srv
    end.uniq!.sort!

    # A zero-filled vertex buffer at least *vertices* × 16 bytes long, which
    # stands in for the streams a mesh lacks. Call it before recording a
    # pass: growing replaces the buffer.
    def zero_vertices_3d(vertices : Int32) : Buffer
      needed = {vertices, 1}.max * 16
      existing = @zero_vertices_3d
      return existing if existing && existing.size >= needed
      wait_pending_submits if existing
      buffer = upload_buffer(Bytes.new(::Math.pw2ceil(needed)))
      existing.try &.close
      @zero_vertices_3d = buffer
    end

    # The largest sample count no greater than *requested* that this device
    # renders color and depth attachments with. A frame that *reads_depth*
    # renders single-sampled on devices that cannot resolve depth.
    def supported_msaa_3d(requested : Int32, reads_depth : Bool) : Int32
      return 1 if reads_depth && !@depth_resolve_3d
      limits = @properties.limits
      counts = limits.framebuffer_color_sample_counts & limits.framebuffer_depth_sample_counts
      Graphics::RenderTarget.supported_msaa(requested) { |count| counts & count.to_u32 != 0 }
    end

    # Encodes one 3D render pass, or with *edges* / *ssao* multiple passes:
    # opaque draws (0), optional raw SSAO into scratch (3), screen-space depth
    # overlays (1), then remaining outline/blended draws (2).
    #
    # With *samples* above 1 (see `#supported_msaa_3d`), the passes draw into
    # multisampled color and depth: the last one resolves color into the
    # output and the opaque pass resolves depth into the single-sampled image
    # that SSAO, edge lines and scene-depth reads sample.
    #
    # The block draws each phase; phase 1 runs as two calls in one render
    # pass, 1 for the SSAO blur and 4 for the edge lines. With a *label*, the
    # mesh phases are timed under it and the SSAO and edge work as `ssao`
    # and `edges` (see `#timer`).
    def render_3d(frame : Graphics::Frame3D, batches : Int32, edges = false, ssao = false, scene_depth = false,
                  samples : Int32 = 1, label : String? = nil, & : V::CommandBuffer, V::DescriptorPool, Array(Buffer), Int32 ->) : Texture
      check
      raise Graphics::Error.new("Render already active") if @active
      target = frame.target
      setup_3d_layout unless @layout_3d
      format = target.format
      phases = if ssao
                 [0, 3, 1, 2]
               elsif edges
                 [0, 1, 2]
               elsif scene_depth
                 [0, 2]
               else
                 [-1]
               end
      passes = phases.map do |phase|
        if phase == 3
          @ssao_raw_pass_3d ||= make_ssao_raw_pass_3d
        elsif phase < 0
          @passes_3d[{format, samples}] ||= make_3d_pass(format, samples: samples)
        else
          @edge_passes_3d[{format, phase, samples}] ||= make_3d_pass(format, phase, samples)
        end
      end
      output = allocate_texture(target.width, target.height, false, target: true, format: color_format_3d(format))
      depth = depth_3d(target.width, target.height)
      scene_depth_tex = scene_depth_3d(target.width, target.height)
      ao_texture = ssao ? ssao_texture_3d(target.width, target.height) : nil
      msaa = msaa_attachments_3d(target, samples) if samples > 1
      framebuffers = phases.map_with_index do |phase, index|
        views = if msaa
                  msaa_views_3d(phase, msaa, output, depth, ao_texture)
                else
                  case phase
                  when 3 then [ao_texture.not_nil!.view]
                  when 1 then [output.view]
                  else        [output.view, depth.view]
                  end
                end
        handle.create_framebuffer(V::FramebufferCreateInfo.new(render_pass: passes[index], attachments: views,
          width: target.width.to_u32, height: target.height.to_u32, layers: 1_u32))
      end
      uniforms = [] of Buffer
      count = {batches.to_u32, 1_u32}.max + (edges ? 1_u32 : 0_u32) + (ssao ? 2_u32 : 0_u32)
      sizes = [
        V::DescriptorPoolSize.new(type: VK::DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, descriptor_count: count * IMAGE_BINDINGS_3D.size.to_u32),
        V::DescriptorPoolSize.new(type: VK::DESCRIPTOR_TYPE_UNIFORM_BUFFER, descriptor_count: count * 2),
      ]
      descriptors = handle.create_descriptor_pool(V::DescriptorPoolCreateInfo.new(max_sets: count, pool_sizes: sizes))
      clear = frame.clear
      color = V::ClearColorValue.new(float32: [clear.red * clear.alpha, clear.green * clear.alpha, clear.blue * clear.alpha, clear.alpha])
      clears = [V::ClearValue.new(color: color), V::ClearValue.new(depth_stencil: V::ClearDepthStencilValue.new(depth: 1_f32))]
      area = V::Rect2D.new(extent: V::Extent2D.new(width: target.width.to_u32, height: target.height.to_u32))
      raw_retire = Array(V::Resource).new(framebuffers.size + 1)
      framebuffers.each { |framebuffer| raw_retire << framebuffer.as(V::Resource) }
      raw_retire << descriptors.as(V::Resource)
      cmd = start_command
      clock = label && pass_clock_3d(cmd, phases, edges, ssao)
      phases.each_with_index do |phase, index|
        if phase == 2 && scene_depth
          copy_depth_3d(cmd, depth, scene_depth_tex)
        end
        cmd.begin_render_pass(V::RenderPassBeginInfo.new(render_pass: passes[index], framebuffer: framebuffers[index], render_area: area,
          clear_values: phase == 1 || phase == 3 ? clears[0, 1] : clears), VK::SUBPASS_CONTENTS_INLINE)
        cmd.set_viewport(0_u32, [V::Viewport.new(width: target.width.to_f32, height: target.height.to_f32, max_depth: 1_f32)])
        cmd.set_scissor(0_u32, [area])
        if phase == 1
          timed_3d(clock, "ssao") { yield cmd, descriptors, uniforms, 1 } if ssao
          timed_3d(clock, "edges") { yield cmd, descriptors, uniforms, 4 } if edges
        else
          timed_3d(clock, phase == 3 ? "ssao" : label || "scene") { yield cmd, descriptors, uniforms, {phase, 0}.max }
        end
        cmd.end_render_pass
      end
      clock.try &.finish
      complete(cmd, buffers: uniforms, raw: raw_retire)
      output
    rescue error
      framebuffers.try &.each(&.release)
      descriptors.try &.release
      uniforms.try &.each(&.close)
      output.try &.close
      raise error
    end

    private alias EdgeShaders = Graphics::Shaders::Edges3D

    # A clock over the queries one frame's *phases* need (two per timed
    # span), or `nil` when the frame has no room left.
    private def pass_clock_3d(cmd : V::CommandBuffer, phases : Array(Int32), edges : Bool, ssao : Bool) : PassClock?
      count = phases.count { |phase| phase != 1 } * 2 + (edges ? 2 : 0) + (ssao ? 2 : 0)
      timer = self.timer
      first = timer.reserve(cmd, count) || return
      PassClock.new(timer, cmd, first)
    end

    private def timed_3d(clock : PassClock?, name : String, &) : Nil
      if clock
        clock.time(name) { yield }
      else
        yield
      end
    end

    private alias SsaoShaders = Graphics::Shaders::Ssao3D

    # The framebuffer attachments of *phase* of a multisampled frame: the
    # multisampled color and depth, plus the image a pass resolves into.
    private def msaa_views_3d(phase : Int32, msaa : Tuple(Texture, Texture), output : Texture, depth : Texture,
                              ao_texture : Texture?) : Array(V::ImageView)
      color, multisampled_depth = msaa
      case phase
      when 3 then [ao_texture.not_nil!.view]
      when 1 then [color.view]
      when 0 then [color.view, multisampled_depth.view, depth.view]
      else        [color.view, multisampled_depth.view, output.view]
      end
    end

    # Multisampled color and depth attachments for *target*, reused while
    # its extent, format and *samples* stay the same.
    private def msaa_attachments_3d(target : Graphics::RenderTarget, samples : Int32) : Tuple(Texture, Texture)
      key = {target.width, target.height, samples, target.format}
      color, depth = @msaa_color_3d, @msaa_depth_3d
      return {color, depth} if color && depth && @msaa_key_3d == key
      wait_pending_submits if color || depth
      color.try &.close
      depth.try &.close
      @msaa_color_3d = @msaa_depth_3d = nil
      @msaa_key_3d = nil
      color = msaa_image_3d(target.width, target.height, samples, color_format_3d(target.format), depth: false)
      depth = msaa_image_3d(target.width, target.height, samples, VK::FORMAT_D32_SFLOAT, depth: true)
      @msaa_color_3d, @msaa_depth_3d, @msaa_key_3d = color, depth, key
      {color, depth}
    rescue error
      color.try &.close
      raise error
    end

    private def msaa_image_3d(width : Int32, height : Int32, samples : Int32, format, depth : Bool) : Texture
      usage = depth ? VK::IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK::IMAGE_USAGE_COLOR_ATTACHMENT_BIT
      image = handle.create_image(V::ImageCreateInfo.new(image_type: VK::IMAGE_TYPE_2D, format: format,
        extent: V::Extent3D.new(width: width.to_u32, height: height.to_u32, depth: 1_u32), mip_levels: 1_u32, array_layers: 1_u32,
        samples: samples.to_u32, tiling: VK::IMAGE_TILING_OPTIMAL, usage: usage,
        sharing_mode: VK::SHARING_MODE_EXCLUSIVE, initial_layout: VK::IMAGE_LAYOUT_UNDEFINED))
      memory = allocate_memory(handle.get_image_memory_requirements(image), VK::MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
      handle.bind_image_memory(image, memory, 0_u64)
      aspect = depth ? VK::IMAGE_ASPECT_DEPTH_BIT : VK::IMAGE_ASPECT_COLOR_BIT
      range = V::ImageSubresourceRange.new(aspect_mask: aspect, level_count: 1_u32, layer_count: 1_u32)
      view = handle.create_image_view(V::ImageViewCreateInfo.new(image: image, view_type: VK::IMAGE_VIEW_TYPE_2D, format: format, subresource_range: range))
      Texture.new(self, image, view, memory, width, height)
    end

    # Draws the edge lines in phase 1 of `#render_3d`; *bytes* is the packed
    # `EdgeUniforms` block.
    def draw_edges_3d(cmd : V::CommandBuffer, descriptors : V::DescriptorPool, uniforms : Array(Buffer),
                      format : Graphics::ColorFormat, bytes : Bytes, samples : Int32 = 1) : Nil
      setup_edge_layout_3d unless @edge_layout_3d
      pipeline = @edge_pipelines_3d[{format, samples}] ||= make_edge_pipeline_3d(format, samples)
      set = handle.allocate_descriptor_sets(V::DescriptorSetAllocateInfo.new(descriptor_pool: descriptors,
        set_layouts: [@edge_bindings_3d.not_nil!])).first
      buffer = allocate_buffer(bytes.size.to_u64, VK::BUFFER_USAGE_UNIFORM_BUFFER_BIT, host: true)
      uniforms << buffer
      copy_host(buffer, bytes, write: true)
      image = V::DescriptorImageInfo.new(sampler: nearest, image_view: @depth_3d.not_nil!.view,
        image_layout: VK::IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL)
      writes = [V::WriteDescriptorSet.new(dst_set: set, descriptor_type: VK::DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, image_info: [image]),
                V::WriteDescriptorSet.new(dst_set: set, dst_binding: 1_u32, descriptor_type: VK::DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                  buffer_info: [V::DescriptorBufferInfo.new(buffer: buffer.handle, range: bytes.size.to_u64)])]
      handle.update_descriptor_sets(writes, [] of V::CopyDescriptorSet)
      cmd.bind_pipeline(VK::PIPELINE_BIND_POINT_GRAPHICS, pipeline)
      cmd.bind_descriptor_sets(VK::PIPELINE_BIND_POINT_GRAPHICS, @edge_layout_3d.not_nil!, 0_u32, [set], [] of UInt32)
      cmd.draw(3_u32, 1_u32, 0_u32, 0_u32)
    end

    private def setup_edge_layout_3d : Nil
      bindings = [
        V::DescriptorSetLayoutBinding.new(binding: 0_u32, descriptor_type: VK::DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
          descriptor_count: 1_u32, stage_flags: VK::SHADER_STAGE_FRAGMENT_BIT),
        V::DescriptorSetLayoutBinding.new(binding: 1_u32, descriptor_type: VK::DESCRIPTOR_TYPE_UNIFORM_BUFFER,
          descriptor_count: 1_u32, stage_flags: VK::SHADER_STAGE_FRAGMENT_BIT),
      ]
      @edge_bindings_3d = handle.create_descriptor_set_layout(V::DescriptorSetLayoutCreateInfo.new(bindings: bindings))
      @edge_layout_3d = handle.create_pipeline_layout(V::PipelineLayoutCreateInfo.new(set_layouts: [@edge_bindings_3d.not_nil!]))
    end

    private def make_edge_pipeline_3d(format : Graphics::ColorFormat, samples : Int32) : V::Pipeline
      vertex = shader_module(EdgeShaders::EDGES_VERTEX.spirv)
      fragment = shader_module(EdgeShaders::EDGES_FRAGMENT.spirv)
      stages = [V::PipelineShaderStageCreateInfo.new(stage: VK::SHADER_STAGE_VERTEX_BIT, module: vertex, name: EdgeShaders::EDGES_VERTEX.name),
                V::PipelineShaderStageCreateInfo.new(stage: VK::SHADER_STAGE_FRAGMENT_BIT, module: fragment, name: EdgeShaders::EDGES_FRAGMENT.name)]
      input = V::PipelineVertexInputStateCreateInfo.new(vertex_binding_descriptions: [] of V::VertexInputBindingDescription,
        vertex_attribute_descriptions: [] of V::VertexInputAttributeDescription)
      blend = V::PipelineColorBlendAttachmentState.new(blend_enable: 1_u32,
        src_color_blend_factor: VK::BLEND_FACTOR_ONE, src_alpha_blend_factor: VK::BLEND_FACTOR_ONE,
        dst_color_blend_factor: VK::BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, dst_alpha_blend_factor: VK::BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        color_blend_op: VK::BLEND_OP_ADD, alpha_blend_op: VK::BLEND_OP_ADD, color_write_mask: 15_u32)
      info = V::GraphicsPipelineCreateInfo.new(stages: stages, vertex_input_state: input,
        input_assembly_state: V::PipelineInputAssemblyStateCreateInfo.new(topology: VK::PRIMITIVE_TOPOLOGY_TRIANGLE_LIST),
        viewport_state: V::PipelineViewportStateCreateInfo.new(viewport_count: 1_u32, scissor_count: 1_u32),
        rasterization_state: V::PipelineRasterizationStateCreateInfo.new(polygon_mode: VK::POLYGON_MODE_FILL,
          cull_mode: VK::CULL_MODE_NONE, front_face: VK::FRONT_FACE_COUNTER_CLOCKWISE, line_width: 1_f32),
        multisample_state: V::PipelineMultisampleStateCreateInfo.new(rasterization_samples: samples.to_u32),
        color_blend_state: V::PipelineColorBlendStateCreateInfo.new(attachments: [blend]),
        dynamic_state: V::PipelineDynamicStateCreateInfo.new(dynamic_states: [VK::DYNAMIC_STATE_VIEWPORT, VK::DYNAMIC_STATE_SCISSOR]),
        layout: @edge_layout_3d.not_nil!, render_pass: @edge_passes_3d[{format, 1, samples}])
      handle.create_graphics_pipelines([info]).first
    end

    # Computes raw occlusion into the scratch target in phase 3; *bytes* is
    # the packed `SsaoUniforms` block.
    def draw_ssao_raw_3d(cmd : V::CommandBuffer, descriptors : V::DescriptorPool, uniforms : Array(Buffer),
                         bytes : Bytes) : Nil
      setup_edge_layout_3d unless @edge_layout_3d
      pipeline = @ssao_raw_pipeline_3d ||= make_ssao_raw_pipeline_3d
      set = handle.allocate_descriptor_sets(V::DescriptorSetAllocateInfo.new(descriptor_pool: descriptors,
        set_layouts: [@edge_bindings_3d.not_nil!])).first
      buffer = allocate_buffer(bytes.size.to_u64, VK::BUFFER_USAGE_UNIFORM_BUFFER_BIT, host: true)
      uniforms << buffer
      copy_host(buffer, bytes, write: true)
      image = V::DescriptorImageInfo.new(sampler: nearest, image_view: @depth_3d.not_nil!.view,
        image_layout: VK::IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL)
      writes = [V::WriteDescriptorSet.new(dst_set: set, descriptor_type: VK::DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, image_info: [image]),
                V::WriteDescriptorSet.new(dst_set: set, dst_binding: 1_u32, descriptor_type: VK::DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                  buffer_info: [V::DescriptorBufferInfo.new(buffer: buffer.handle, range: bytes.size.to_u64)])]
      handle.update_descriptor_sets(writes, [] of V::CopyDescriptorSet)
      cmd.bind_pipeline(VK::PIPELINE_BIND_POINT_GRAPHICS, pipeline)
      cmd.bind_descriptor_sets(VK::PIPELINE_BIND_POINT_GRAPHICS, @edge_layout_3d.not_nil!, 0_u32, [set], [] of UInt32)
      cmd.draw(3_u32, 1_u32, 0_u32, 0_u32)
    end

    def draw_ssao_blur_3d(cmd : V::CommandBuffer, descriptors : V::DescriptorPool, uniforms : Array(Buffer),
                          format : Graphics::ColorFormat, bytes : Bytes, samples : Int32 = 1) : Nil
      setup_ssao_blur_layout_3d unless @ssao_blur_layout_3d
      pipeline = @ssao_blur_pipelines_3d[{format, samples}] ||= make_ssao_blur_pipeline_3d(format, samples)
      set = handle.allocate_descriptor_sets(V::DescriptorSetAllocateInfo.new(descriptor_pool: descriptors,
        set_layouts: [@ssao_blur_bindings_3d.not_nil!])).first
      buffer = allocate_buffer(bytes.size.to_u64, VK::BUFFER_USAGE_UNIFORM_BUFFER_BIT, host: true)
      uniforms << buffer
      copy_host(buffer, bytes, write: true)
      depth_info = V::DescriptorImageInfo.new(sampler: nearest, image_view: @depth_3d.not_nil!.view,
        image_layout: VK::IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL)
      ao_info = V::DescriptorImageInfo.new(sampler: nearest, image_view: @ssao_3d.not_nil!.view,
        image_layout: VK::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
      writes = [V::WriteDescriptorSet.new(dst_set: set, dst_binding: 0_u32, descriptor_type: VK::DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, image_info: [depth_info]),
                V::WriteDescriptorSet.new(dst_set: set, dst_binding: 1_u32, descriptor_type: VK::DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                  buffer_info: [V::DescriptorBufferInfo.new(buffer: buffer.handle, range: bytes.size.to_u64)]),
                V::WriteDescriptorSet.new(dst_set: set, dst_binding: 2_u32, descriptor_type: VK::DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, image_info: [ao_info])]
      handle.update_descriptor_sets(writes, [] of V::CopyDescriptorSet)
      cmd.bind_pipeline(VK::PIPELINE_BIND_POINT_GRAPHICS, pipeline)
      cmd.bind_descriptor_sets(VK::PIPELINE_BIND_POINT_GRAPHICS, @ssao_blur_layout_3d.not_nil!, 0_u32, [set], [] of UInt32)
      cmd.draw(3_u32, 1_u32, 0_u32, 0_u32)
    end

    private def setup_ssao_blur_layout_3d : Nil
      bindings = [
        V::DescriptorSetLayoutBinding.new(binding: 0_u32, descriptor_type: VK::DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
          descriptor_count: 1_u32, stage_flags: VK::SHADER_STAGE_FRAGMENT_BIT),
        V::DescriptorSetLayoutBinding.new(binding: 1_u32, descriptor_type: VK::DESCRIPTOR_TYPE_UNIFORM_BUFFER,
          descriptor_count: 1_u32, stage_flags: VK::SHADER_STAGE_FRAGMENT_BIT),
        V::DescriptorSetLayoutBinding.new(binding: 2_u32, descriptor_type: VK::DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
          descriptor_count: 1_u32, stage_flags: VK::SHADER_STAGE_FRAGMENT_BIT),
      ]
      @ssao_blur_bindings_3d = handle.create_descriptor_set_layout(V::DescriptorSetLayoutCreateInfo.new(bindings: bindings))
      @ssao_blur_layout_3d = handle.create_pipeline_layout(V::PipelineLayoutCreateInfo.new(set_layouts: [@ssao_blur_bindings_3d.not_nil!]))
    end

    private def make_ssao_raw_pass_3d : V::RenderPass
      color = V::AttachmentDescription.new(format: VK::FORMAT_R8G8B8A8_UNORM, samples: VK::SAMPLE_COUNT_1_BIT,
        load_op: VK::ATTACHMENT_LOAD_OP_DONT_CARE, store_op: VK::ATTACHMENT_STORE_OP_STORE,
        stencil_load_op: VK::ATTACHMENT_LOAD_OP_DONT_CARE, stencil_store_op: VK::ATTACHMENT_STORE_OP_DONT_CARE,
        initial_layout: VK::IMAGE_LAYOUT_UNDEFINED, final_layout: VK::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
      ref = V::AttachmentReference.new(attachment: 0_u32, layout: VK::IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)
      subpass = V::SubpassDescription.new(pipeline_bind_point: VK::PIPELINE_BIND_POINT_GRAPHICS, color_attachments: [ref])
      deps = [
        V::SubpassDependency.new(src_subpass: VK::SUBPASS_EXTERNAL, dst_subpass: 0_u32,
          src_stage_mask: VK::PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
          dst_stage_mask: VK::PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK::PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
          src_access_mask: VK::ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
          dst_access_mask: VK::ACCESS_SHADER_READ_BIT | VK::ACCESS_COLOR_ATTACHMENT_WRITE_BIT),
        V::SubpassDependency.new(src_subpass: 0_u32, dst_subpass: VK::SUBPASS_EXTERNAL,
          src_stage_mask: VK::PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
          dst_stage_mask: VK::PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
          src_access_mask: VK::ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
          dst_access_mask: VK::ACCESS_SHADER_READ_BIT),
      ]
      handle.create_render_pass(V::RenderPassCreateInfo.new(attachments: [color], subpasses: [subpass], dependencies: deps))
    end

    private def make_ssao_raw_pipeline_3d : V::Pipeline
      vertex = shader_module(SsaoShaders::SSAO_VERTEX.spirv)
      fragment = shader_module(SsaoShaders::SSAO_FRAGMENT.spirv)
      stages = [V::PipelineShaderStageCreateInfo.new(stage: VK::SHADER_STAGE_VERTEX_BIT, module: vertex, name: SsaoShaders::SSAO_VERTEX.name),
                V::PipelineShaderStageCreateInfo.new(stage: VK::SHADER_STAGE_FRAGMENT_BIT, module: fragment, name: SsaoShaders::SSAO_FRAGMENT.name)]
      input = V::PipelineVertexInputStateCreateInfo.new(vertex_binding_descriptions: [] of V::VertexInputBindingDescription,
        vertex_attribute_descriptions: [] of V::VertexInputAttributeDescription)
      blend = V::PipelineColorBlendAttachmentState.new(blend_enable: 0_u32, color_write_mask: 15_u32)
      info = V::GraphicsPipelineCreateInfo.new(stages: stages, vertex_input_state: input,
        input_assembly_state: V::PipelineInputAssemblyStateCreateInfo.new(topology: VK::PRIMITIVE_TOPOLOGY_TRIANGLE_LIST),
        viewport_state: V::PipelineViewportStateCreateInfo.new(viewport_count: 1_u32, scissor_count: 1_u32),
        rasterization_state: V::PipelineRasterizationStateCreateInfo.new(polygon_mode: VK::POLYGON_MODE_FILL,
          cull_mode: VK::CULL_MODE_NONE, front_face: VK::FRONT_FACE_COUNTER_CLOCKWISE, line_width: 1_f32),
        multisample_state: V::PipelineMultisampleStateCreateInfo.new(rasterization_samples: VK::SAMPLE_COUNT_1_BIT),
        color_blend_state: V::PipelineColorBlendStateCreateInfo.new(attachments: [blend]),
        dynamic_state: V::PipelineDynamicStateCreateInfo.new(dynamic_states: [VK::DYNAMIC_STATE_VIEWPORT, VK::DYNAMIC_STATE_SCISSOR]),
        layout: @edge_layout_3d.not_nil!, render_pass: @ssao_raw_pass_3d.not_nil!)
      handle.create_graphics_pipelines([info]).first
    end

    private def make_ssao_blur_pipeline_3d(format : Graphics::ColorFormat, samples : Int32) : V::Pipeline
      vertex = shader_module(SsaoShaders::SSAO_VERTEX.spirv)
      fragment = shader_module(SsaoShaders::SSAO_BLUR_FRAGMENT.spirv)
      stages = [V::PipelineShaderStageCreateInfo.new(stage: VK::SHADER_STAGE_VERTEX_BIT, module: vertex, name: SsaoShaders::SSAO_VERTEX.name),
                V::PipelineShaderStageCreateInfo.new(stage: VK::SHADER_STAGE_FRAGMENT_BIT, module: fragment, name: SsaoShaders::SSAO_BLUR_FRAGMENT.name)]
      input = V::PipelineVertexInputStateCreateInfo.new(vertex_binding_descriptions: [] of V::VertexInputBindingDescription,
        vertex_attribute_descriptions: [] of V::VertexInputAttributeDescription)
      blend = V::PipelineColorBlendAttachmentState.new(blend_enable: 1_u32,
        src_color_blend_factor: VK::BLEND_FACTOR_ONE, src_alpha_blend_factor: VK::BLEND_FACTOR_ONE,
        dst_color_blend_factor: VK::BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, dst_alpha_blend_factor: VK::BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        color_blend_op: VK::BLEND_OP_ADD, alpha_blend_op: VK::BLEND_OP_ADD, color_write_mask: 15_u32)
      info = V::GraphicsPipelineCreateInfo.new(stages: stages, vertex_input_state: input,
        input_assembly_state: V::PipelineInputAssemblyStateCreateInfo.new(topology: VK::PRIMITIVE_TOPOLOGY_TRIANGLE_LIST),
        viewport_state: V::PipelineViewportStateCreateInfo.new(viewport_count: 1_u32, scissor_count: 1_u32),
        rasterization_state: V::PipelineRasterizationStateCreateInfo.new(polygon_mode: VK::POLYGON_MODE_FILL,
          cull_mode: VK::CULL_MODE_NONE, front_face: VK::FRONT_FACE_COUNTER_CLOCKWISE, line_width: 1_f32),
        multisample_state: V::PipelineMultisampleStateCreateInfo.new(rasterization_samples: samples.to_u32),
        color_blend_state: V::PipelineColorBlendStateCreateInfo.new(attachments: [blend]),
        dynamic_state: V::PipelineDynamicStateCreateInfo.new(dynamic_states: [VK::DYNAMIC_STATE_VIEWPORT, VK::DYNAMIC_STATE_SCISSOR]),
        layout: @ssao_blur_layout_3d.not_nil!, render_pass: @edge_passes_3d[{format, 1, samples}])
      handle.create_graphics_pipelines([info]).first
    end

    private def ssao_texture_3d(width : Int32, height : Int32) : Texture
      old = @ssao_3d
      return old if old && old.width == width && old.height == height
      wait_pending_submits if old
      output = allocate_texture(width, height, false, target: true)
      old.try &.close
      @ssao_3d = output
    end

    # Draws *batch* with *block*, its packed Draw3D uniforms, and
    # *parameters*, its material's parameter block. *streams* holds the
    # vertex buffers by attribute location; `#zero_vertices_3d` stands in for
    # missing ones, and *blank* for every texture binding nothing else fills.
    # *lightmap* is the material's baked lightmap, if any, sampled with
    # *lightmap_sampler*.
    def draw_3d(cmd : V::CommandBuffer, descriptors : V::DescriptorPool, uniforms : Array(Buffer),
                batch : Graphics::DrawBatch3D, block : Bytes, parameters : Bytes?, streams : StaticArray(Buffer?, 10),
                indices : Buffer, texture : Texture, shadow : Texture, specular : Texture,
                maps : Array(Tuple(Texture, Graphics::Sampler3D)), blank : Texture,
                lightmap : Texture?, lightmap_sampler : Graphics::Sampler3D, format : Graphics::ColorFormat,
                program : Graphics::Fragment3D?, flip_cull : Bool = false, samples : Int32 = 1,
                debug : DebugMode3D = DebugMode3D::None,
                *, probe_volume : Texture? = nil, cluster_data : Texture? = nil,
                vertex : Graphics::Vertex3D? = nil, morph_targets : Texture? = nil,
                reflection_probe : Texture? = nil, cluster_grid : Texture? = nil,
                instance_matrices : Bytes? = nil) : Nil
      draw = batch.draw
      material = draw.material
      layout = @layout_3d.not_nil!
      bindings = Graphics::Shaders::Mesh3D::BINDINGS
      set = handle.allocate_descriptor_sets(V::DescriptorSetAllocateInfo.new(descriptor_pool: descriptors,
        set_layouts: [@bindings_3d.not_nil!])).first
      repeat_u = sampler_3d(Graphics::Sampler3D.new(wrap_u: :repeat))
      writes = [
        image_write_3d(set, bindings["base"], sampler_3d(material.sampler.for_levels(texture.levels)), texture.view),
        image_write_3d(set, bindings["shadowImage"], nearest, shadow.view),
        image_write_3d(set, bindings["specularImage"], repeat_u, specular.view),
        image_write_3d(set, bindings["sceneDepthImage"], nearest, @scene_depth_3d.not_nil!.view,
          VK::IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL),
        buffer_write_3d(set, bindings["draw"], block, uniforms),
      ]
      maps.each_with_index do |(map, settings), index|
        writes << image_write_3d(set, bindings[PHYSICAL_MAPS_3D[index]], sampler_3d(settings.for_levels(map.levels)), map.view)
      end
      filled = {"base", "shadowImage", "specularImage", "sceneDepthImage"}.map { |name| bindings[name].to_u32 }.to_a
      maps.size.times { |index| filled << bindings[PHYSICAL_MAPS_3D[index]].to_u32 }
      if baked = lightmap
        writes << image_write_3d(set, bindings["lightmapImage"], sampler_3d(lightmap_sampler.for_levels(baked.levels)), baked.view)
        filled << bindings["lightmapImage"].to_u32
      end
      if pv = probe_volume
        writes << image_write_3d(set, bindings["probeVolumeImage"], nearest, pv.view)
        filled << bindings["probeVolumeImage"].to_u32
      end
      if cd = cluster_data
        writes << image_write_3d(set, bindings["clusterDataImage"], nearest, cd.view)
        filled << bindings["clusterDataImage"].to_u32
      end
      if mt = morph_targets
        writes << image_write_3d(set, bindings["morphTargetsImage"], nearest, mt.view)
        filled << bindings["morphTargetsImage"].to_u32
      end
      if rp = reflection_probe
        writes << image_write_3d(set, bindings["reflectionProbeImage"], repeat_u, rp.view)
        filled << bindings["reflectionProbeImage"].to_u32
      end
      if cg = cluster_grid
        writes << image_write_3d(set, bindings["clusterGridImage"], nearest, cg.view)
        filled << bindings["clusterGridImage"].to_u32
      end
      IMAGE_BINDINGS_3D.each do |binding|
        writes << image_write_3d(set, binding, sampler_3d(Graphics::Sampler3D.new), blank.view) unless filled.includes?(binding)
      end
      parameters.try { |values| writes << buffer_write_3d(set, PARAMETER_BINDING_3D, values, uniforms) }
      handle.update_descriptor_sets(writes, [] of V::CopyDescriptorSet)
      alpha_key = material.alpha.translucent? ? material.alpha : Graphics::Alpha3D::Opaque
      unless debug.none?
        program = nil
        vertex = nil
      end
      key = {format, vertex, program, alpha_key, material.depth_write?, material.double_sided?, flip_cull, samples, debug}
      unless @pipelines_3d.has_key?(key)
        setup_pipelines_3d(@passes_3d[{format, samples}] ||= make_3d_pass(format, samples: samples), format, program, flip_cull, samples, debug, vertex: vertex)
      end
      cmd.bind_pipeline(VK::PIPELINE_BIND_POINT_GRAPHICS, @pipelines_3d[key])
      cmd.bind_descriptor_sets(VK::PIPELINE_BIND_POINT_GRAPHICS, layout, 0_u32, [set], [] of UInt32)
      zeros = @zero_vertices_3d || raise ArgumentError.new("Reserve zero vertices before drawing")
      raise ArgumentError.new("Zero vertex buffer is smaller than the mesh") if zeros.size < draw.mesh.vertex_count * 16
      inst_handle = if inst_bytes = instance_matrices
                      inst_buf = allocate_buffer(inst_bytes.size.to_u64, VK::BUFFER_USAGE_VERTEX_BUFFER_BIT, host: true)
                      uniforms << inst_buf
                      copy_host(inst_buf, inst_bytes, write: true)
                      inst_buf.handle
                    else
                      zeros.handle
                    end
      vertex_handles = streams.map { |stream| (stream || zeros).handle }.to_a
      vertex_handles << inst_handle
      cmd.bind_vertex_buffers(0_u32, vertex_handles, Array.new(vertex_handles.size, 0_u64))
      cmd.bind_index_buffer(indices.handle, 0_u64, VK::INDEX_TYPE_UINT32)
      cmd.draw_indexed(draw.mesh.indices.size.to_u32, batch.size.to_u32, 0_u32, 0, 0_u32)
    end

    private def image_write_3d(set, binding : Int, sampler : V::Sampler, view, layout = VK::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) : V::WriteDescriptorSet
      info = V::DescriptorImageInfo.new(sampler: sampler, image_view: view, image_layout: layout)
      V::WriteDescriptorSet.new(dst_set: set, dst_binding: binding.to_u32, descriptor_type: VK::DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        image_info: [info])
    end

    # Uploads *bytes* to a host-visible uniform buffer released with the pass in *uniforms*.
    private def buffer_write_3d(set, binding : Int, bytes : Bytes, uniforms : Array(Buffer)) : V::WriteDescriptorSet
      buffer = allocate_buffer(bytes.size.to_u64, VK::BUFFER_USAGE_UNIFORM_BUFFER_BIT, host: true)
      uniforms << buffer
      copy_host(buffer, bytes, write: true)
      V::WriteDescriptorSet.new(dst_set: set, dst_binding: binding.to_u32, descriptor_type: VK::DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        buffer_info: [V::DescriptorBufferInfo.new(buffer: buffer.handle, range: bytes.size.to_u64)])
    end

    # The Vulkan format of *format* color attachments, checking HDR support.
    private def color_format_3d(format : Graphics::ColorFormat)
      native = Device.vk_color_format(format)
      if format.hdr?
        required = VK::FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK::FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT |
                   VK::FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK::FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT
        features = physical.get_format_properties(native).optimal_tiling_features
        raise ArgumentError.new("Vulkan device lacks blendable #{format} targets") unless features & required == required
      end
      native
    end

    # The 3D render pass, or with *phase* 0, 1 or 2 one of the three passes
    # of a frame with edge lines: 0 clears and keeps depth readable, 1 loads
    # color without depth, 2 loads both and hands the color on for sampling.
    # With *samples* above 1, see `#make_msaa_3d_pass`.
    private def make_3d_pass(format : Graphics::ColorFormat, phase = -1, samples = 1) : V::RenderPass
      return make_msaa_3d_pass(format, phase, samples) if samples > 1
      native = color_format_3d(format)
      attachment = VK::IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
      depth_read = VK::IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
      color = V::AttachmentDescription.new(format: native, samples: VK::SAMPLE_COUNT_1_BIT,
        load_op: phase > 0 ? VK::ATTACHMENT_LOAD_OP_LOAD : VK::ATTACHMENT_LOAD_OP_CLEAR, store_op: VK::ATTACHMENT_STORE_OP_STORE,
        stencil_load_op: VK::ATTACHMENT_LOAD_OP_DONT_CARE, stencil_store_op: VK::ATTACHMENT_STORE_OP_DONT_CARE,
        initial_layout: phase > 0 ? attachment : VK::IMAGE_LAYOUT_UNDEFINED,
        final_layout: phase == 0 || phase == 1 ? attachment : VK::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
      depth = V::AttachmentDescription.new(format: VK::FORMAT_D32_SFLOAT, samples: VK::SAMPLE_COUNT_1_BIT,
        load_op: phase == 2 ? VK::ATTACHMENT_LOAD_OP_LOAD : VK::ATTACHMENT_LOAD_OP_CLEAR,
        store_op: phase == 0 ? VK::ATTACHMENT_STORE_OP_STORE : VK::ATTACHMENT_STORE_OP_DONT_CARE,
        stencil_load_op: VK::ATTACHMENT_LOAD_OP_DONT_CARE, stencil_store_op: VK::ATTACHMENT_STORE_OP_DONT_CARE,
        initial_layout: phase == 2 ? depth_read : VK::IMAGE_LAYOUT_UNDEFINED,
        final_layout: phase == 0 ? depth_read : VK::IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
      color_ref = V::AttachmentReference.new(attachment: 0_u32, layout: attachment)
      depth_ref = V::AttachmentReference.new(attachment: 1_u32, layout: VK::IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
      if phase == 1
        subpass = V::SubpassDescription.new(pipeline_bind_point: VK::PIPELINE_BIND_POINT_GRAPHICS, color_attachments: [color_ref])
        deps = [V::SubpassDependency.new(src_subpass: VK::SUBPASS_EXTERNAL, dst_subpass: 0_u32,
          src_stage_mask: VK::PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK::PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
          dst_stage_mask: VK::PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK::PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
          src_access_mask: VK::ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK::ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
          dst_access_mask: VK::ACCESS_SHADER_READ_BIT | VK::ACCESS_COLOR_ATTACHMENT_READ_BIT | VK::ACCESS_COLOR_ATTACHMENT_WRITE_BIT)]
        return handle.create_render_pass(V::RenderPassCreateInfo.new(attachments: [color], subpasses: [subpass], dependencies: deps))
      end
      subpass = V::SubpassDescription.new(pipeline_bind_point: VK::PIPELINE_BIND_POINT_GRAPHICS,
        color_attachments: [color_ref], depth_stencil_attachment: depth_ref)
      handle.create_render_pass(V::RenderPassCreateInfo.new(attachments: [color, depth], subpasses: [subpass], dependencies: scene_dependencies_3d))
    end

    # Dependencies of a pass that draws meshes: on earlier color writes and
    # depth reads, and of later sampling or copying on its color writes
    # (which include multisample resolves).
    private def scene_dependencies_3d : Array(V::SubpassDependency)
      [
        V::SubpassDependency.new(src_subpass: VK::SUBPASS_EXTERNAL, dst_subpass: 0_u32,
          src_stage_mask: VK::PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK::PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
          dst_stage_mask: VK::PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK::PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
          src_access_mask: VK::ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
          dst_access_mask: VK::ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK::ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                           VK::ACCESS_COLOR_ATTACHMENT_READ_BIT | VK::ACCESS_COLOR_ATTACHMENT_WRITE_BIT),
        V::SubpassDependency.new(src_subpass: VK::SUBPASS_EXTERNAL, dst_subpass: 0_u32,
          src_stage_mask: VK::PIPELINE_STAGE_TOP_OF_PIPE_BIT,
          dst_stage_mask: VK::PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK::PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
          dst_access_mask: VK::ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK::ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT),
        V::SubpassDependency.new(src_subpass: 0_u32, dst_subpass: VK::SUBPASS_EXTERNAL,
          src_stage_mask: VK::PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
          dst_stage_mask: VK::PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK::PIPELINE_STAGE_TRANSFER_BIT,
          src_access_mask: VK::ACCESS_COLOR_ATTACHMENT_WRITE_BIT, dst_access_mask: VK::ACCESS_SHADER_READ_BIT | VK::ACCESS_TRANSFER_READ_BIT),
      ]
    end

    # A multisampled counterpart of `#make_3d_pass` with attachments
    # [color, depth, resolve] (all *samples* per pixel but the resolve): the
    # single pass (-1) and phase 2 resolve color into the output, phase 0
    # (`#make_msaa_opaque_pass_3d`) resolves depth instead, and phase 1 draws
    # into the multisampled color alone. Multisampled attachments stay in
    # attachment layouts between phases; only the resolve targets are sampled.
    private def make_msaa_3d_pass(format : Graphics::ColorFormat, phase : Int32, samples : Int32) : V::RenderPass
      return make_msaa_opaque_pass_3d(format, samples) if phase == 0
      native = color_format_3d(format)
      attachment = VK::IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
      depth_layout = VK::IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
      color = V::AttachmentDescription.new(format: native, samples: samples.to_u32,
        load_op: phase > 0 ? VK::ATTACHMENT_LOAD_OP_LOAD : VK::ATTACHMENT_LOAD_OP_CLEAR,
        store_op: phase == 1 ? VK::ATTACHMENT_STORE_OP_STORE : VK::ATTACHMENT_STORE_OP_DONT_CARE,
        stencil_load_op: VK::ATTACHMENT_LOAD_OP_DONT_CARE, stencil_store_op: VK::ATTACHMENT_STORE_OP_DONT_CARE,
        initial_layout: phase > 0 ? attachment : VK::IMAGE_LAYOUT_UNDEFINED, final_layout: attachment)
      color_ref = V::AttachmentReference.new(attachment: 0_u32, layout: attachment)
      if phase == 1
        subpass = V::SubpassDescription.new(pipeline_bind_point: VK::PIPELINE_BIND_POINT_GRAPHICS, color_attachments: [color_ref])
        deps = [V::SubpassDependency.new(src_subpass: VK::SUBPASS_EXTERNAL, dst_subpass: 0_u32,
          src_stage_mask: VK::PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK::PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
          dst_stage_mask: VK::PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK::PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
          src_access_mask: VK::ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK::ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
          dst_access_mask: VK::ACCESS_SHADER_READ_BIT | VK::ACCESS_COLOR_ATTACHMENT_READ_BIT | VK::ACCESS_COLOR_ATTACHMENT_WRITE_BIT)]
        return handle.create_render_pass(V::RenderPassCreateInfo.new(attachments: [color], subpasses: [subpass], dependencies: deps))
      end
      depth = V::AttachmentDescription.new(format: VK::FORMAT_D32_SFLOAT, samples: samples.to_u32,
        load_op: phase == 2 ? VK::ATTACHMENT_LOAD_OP_LOAD : VK::ATTACHMENT_LOAD_OP_CLEAR, store_op: VK::ATTACHMENT_STORE_OP_DONT_CARE,
        stencil_load_op: VK::ATTACHMENT_LOAD_OP_DONT_CARE, stencil_store_op: VK::ATTACHMENT_STORE_OP_DONT_CARE,
        initial_layout: phase == 2 ? depth_layout : VK::IMAGE_LAYOUT_UNDEFINED, final_layout: depth_layout)
      resolve = V::AttachmentDescription.new(format: native, samples: VK::SAMPLE_COUNT_1_BIT,
        load_op: VK::ATTACHMENT_LOAD_OP_DONT_CARE, store_op: VK::ATTACHMENT_STORE_OP_STORE,
        stencil_load_op: VK::ATTACHMENT_LOAD_OP_DONT_CARE, stencil_store_op: VK::ATTACHMENT_STORE_OP_DONT_CARE,
        initial_layout: VK::IMAGE_LAYOUT_UNDEFINED, final_layout: VK::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
      subpass = V::SubpassDescription.new(pipeline_bind_point: VK::PIPELINE_BIND_POINT_GRAPHICS, color_attachments: [color_ref],
        resolve_attachments: [V::AttachmentReference.new(attachment: 2_u32, layout: attachment)],
        depth_stencil_attachment: V::AttachmentReference.new(attachment: 1_u32, layout: depth_layout))
      handle.create_render_pass(V::RenderPassCreateInfo.new(attachments: [color, depth, resolve], subpasses: [subpass],
        dependencies: scene_dependencies_3d))
    end

    # The opaque phase of a multisampled frame whose depth is read later:
    # keeps the multisampled color and depth for the next phases and resolves
    # depth (sample 0) into the single-sampled depth image, left readable.
    # Depth resolves need `vkCreateRenderPass2` (Vulkan 1.2).
    private def make_msaa_opaque_pass_3d(format : Graphics::ColorFormat, samples : Int32) : V::RenderPass
      attachment = VK::IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
      depth_layout = VK::IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
      keep = VK::ATTACHMENT_STORE_OP_STORE
      color = V::AttachmentDescription2.new(format: color_format_3d(format), samples: samples.to_u32,
        load_op: VK::ATTACHMENT_LOAD_OP_CLEAR, store_op: keep,
        stencil_load_op: VK::ATTACHMENT_LOAD_OP_DONT_CARE, stencil_store_op: VK::ATTACHMENT_STORE_OP_DONT_CARE,
        initial_layout: VK::IMAGE_LAYOUT_UNDEFINED, final_layout: attachment)
      depth = V::AttachmentDescription2.new(format: VK::FORMAT_D32_SFLOAT, samples: samples.to_u32,
        load_op: VK::ATTACHMENT_LOAD_OP_CLEAR, store_op: keep,
        stencil_load_op: VK::ATTACHMENT_LOAD_OP_DONT_CARE, stencil_store_op: VK::ATTACHMENT_STORE_OP_DONT_CARE,
        initial_layout: VK::IMAGE_LAYOUT_UNDEFINED, final_layout: depth_layout)
      resolved = V::AttachmentDescription2.new(format: VK::FORMAT_D32_SFLOAT, samples: VK::SAMPLE_COUNT_1_BIT,
        load_op: VK::ATTACHMENT_LOAD_OP_DONT_CARE, store_op: keep,
        stencil_load_op: VK::ATTACHMENT_LOAD_OP_DONT_CARE, stencil_store_op: VK::ATTACHMENT_STORE_OP_DONT_CARE,
        initial_layout: VK::IMAGE_LAYOUT_UNDEFINED, final_layout: VK::IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL)
      resolve = DepthResolve3D.new(attachment: V::AttachmentReference2.new(attachment: 2_u32, layout: depth_layout,
        aspect_mask: VK::IMAGE_ASPECT_DEPTH_BIT))
      subpass = V::SubpassDescription2.new(pipeline_bind_point: VK::PIPELINE_BIND_POINT_GRAPHICS, next: resolve,
        color_attachments: [V::AttachmentReference2.new(attachment: 0_u32, layout: attachment, aspect_mask: VK::IMAGE_ASPECT_COLOR_BIT)],
        depth_stencil_attachment: V::AttachmentReference2.new(attachment: 1_u32, layout: depth_layout, aspect_mask: VK::IMAGE_ASPECT_DEPTH_BIT))
      dependencies = scene_dependencies_3d.map do |dependency|
        V::SubpassDependency2.new(src_subpass: dependency.src_subpass, dst_subpass: dependency.dst_subpass,
          src_stage_mask: dependency.src_stage_mask, dst_stage_mask: dependency.dst_stage_mask,
          src_access_mask: dependency.src_access_mask, dst_access_mask: dependency.dst_access_mask)
      end
      handle.create_render_pass2(V::RenderPassCreateInfo2.new(attachments: [color, depth, resolved], subpasses: [subpass],
        dependencies: dependencies))
    end

    private def setup_3d_layout
      bindings = [
        V::DescriptorSetLayoutBinding.new(binding: 0_u32, descriptor_type: VK::DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
          descriptor_count: 1_u32, stage_flags: VK::SHADER_STAGE_FRAGMENT_BIT),
        V::DescriptorSetLayoutBinding.new(binding: 1_u32, descriptor_type: VK::DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
          descriptor_count: 1_u32, stage_flags: VK::SHADER_STAGE_FRAGMENT_BIT),
        V::DescriptorSetLayoutBinding.new(binding: 2_u32, descriptor_type: VK::DESCRIPTOR_TYPE_UNIFORM_BUFFER,
          descriptor_count: 1_u32, stage_flags: VK::SHADER_STAGE_VERTEX_BIT | VK::SHADER_STAGE_FRAGMENT_BIT),
      ]
      IMAGE_BINDINGS_3D.each do |binding|
        next if binding <= 1
        bindings << V::DescriptorSetLayoutBinding.new(binding: binding, descriptor_type: VK::DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
          descriptor_count: 1_u32, stage_flags: VK::SHADER_STAGE_VERTEX_BIT | VK::SHADER_STAGE_FRAGMENT_BIT)
      end
      bindings << V::DescriptorSetLayoutBinding.new(binding: PARAMETER_BINDING_3D, descriptor_type: VK::DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        descriptor_count: 1_u32, stage_flags: VK::SHADER_STAGE_VERTEX_BIT | VK::SHADER_STAGE_FRAGMENT_BIT)
      @bindings_3d = handle.create_descriptor_set_layout(V::DescriptorSetLayoutCreateInfo.new(bindings: bindings))
      @layout_3d = handle.create_pipeline_layout(V::PipelineLayoutCreateInfo.new(set_layouts: [@bindings_3d.not_nil!]))
    rescue error
      close_3d
      raise error
    end

    private def setup_pipelines_3d(pass, format : Graphics::ColorFormat, custom : Graphics::Fragment3D? = nil, flip_cull : Bool = false,
                                   sample_count : Int32 = 1, debug : DebugMode3D = DebugMode3D::None,
                                   *, vertex : Graphics::Vertex3D? = nil)
      vert_mod, vert_name = if vertex
                              {vertex.with_spirv { |spirv| shader_module(spirv) }, vertex.name}
                            else
                              vertex_entry = Graphics::Shaders::Mesh3D::MESH3D_VERTEX
                              {shader_module(vertex_entry.spirv), vertex_entry.name}
                            end
      fragment, entry = if custom
                          {custom.with_spirv { |spirv| shader_module(spirv) }, custom.name}
                        else
                          {shader_module(Graphics::Shaders::Mesh3D::MESH3D_FRAGMENT.spirv), Graphics::Shaders::Mesh3D::MESH3D_FRAGMENT.name}
                        end
      stages = [V::PipelineShaderStageCreateInfo.new(stage: VK::SHADER_STAGE_VERTEX_BIT, module: vert_mod, name: vert_name),
                V::PipelineShaderStageCreateInfo.new(stage: VK::SHADER_STAGE_FRAGMENT_BIT, module: fragment, name: entry)]
      va = VERTEX_FORMATS_3D.map_with_index { |format, i| V::VertexInputAttributeDescription.new(location: i.to_u32, binding: i.to_u32, format: format) }.to_a
      4.times do |col|
        va << V::VertexInputAttributeDescription.new(location: (10 + col).to_u32, binding: 10_u32,
          format: VK::FORMAT_R32G32B32A32_SFLOAT, offset: (col * 16).to_u32)
      end
      vb = VERTEX_STRIDES_3D.map_with_index { |stride, i| V::VertexInputBindingDescription.new(binding: i.to_u32, stride: stride) }.to_a
      vb << V::VertexInputBindingDescription.new(binding: 10_u32, stride: 64_u32, input_rate: VK::VERTEX_INPUT_RATE_INSTANCE)
      input = V::PipelineVertexInputStateCreateInfo.new(vertex_binding_descriptions: vb, vertex_attribute_descriptions: va)
      assembly = V::PipelineInputAssemblyStateCreateInfo.new(topology: VK::PRIMITIVE_TOPOLOGY_TRIANGLE_LIST)
      viewport = V::PipelineViewportStateCreateInfo.new(viewport_count: 1_u32, scissor_count: 1_u32)
      samples = V::PipelineMultisampleStateCreateInfo.new(rasterization_samples: sample_count.to_u32)
      dynamic = V::PipelineDynamicStateCreateInfo.new(dynamic_states: [VK::DYNAMIC_STATE_VIEWPORT, VK::DYNAMIC_STATE_SCISSOR])
      builds = {} of PipelineKey3D => V::Pipeline
      front_face = flip_cull ? VK::FRONT_FACE_CLOCKWISE : VK::FRONT_FACE_COUNTER_CLOCKWISE
      {Graphics::Alpha3D::Opaque, Graphics::Alpha3D::Blend, Graphics::Alpha3D::Additive, Graphics::Alpha3D::Multiply}.each do |alpha_mode|
        {false, true}.each do |depth_write|
          {false, true}.each do |double_sided|
            raster = V::PipelineRasterizationStateCreateInfo.new(polygon_mode: polygon_mode_3d(debug),
              cull_mode: double_sided ? VK::CULL_MODE_NONE : VK::CULL_MODE_BACK_BIT, front_face: front_face, line_width: 1_f32)
            overdraw = debug.overdraw?
            depth = V::PipelineDepthStencilStateCreateInfo.new(depth_test_enable: overdraw ? 0_u32 : 1_u32,
              depth_write_enable: depth_write && !overdraw ? 1_u32 : 0_u32, depth_compare_op: VK::COMPARE_OP_LESS)
            blend_attachment = if overdraw
                                 V::PipelineColorBlendAttachmentState.new(blend_enable: 1_u32,
                                   src_color_blend_factor: VK::BLEND_FACTOR_ONE, src_alpha_blend_factor: VK::BLEND_FACTOR_ONE,
                                   dst_color_blend_factor: VK::BLEND_FACTOR_ONE, dst_alpha_blend_factor: VK::BLEND_FACTOR_ONE,
                                   color_blend_op: VK::BLEND_OP_ADD, alpha_blend_op: VK::BLEND_OP_ADD, color_write_mask: 15_u32)
                               elsif alpha_mode.additive?
                                 V::PipelineColorBlendAttachmentState.new(blend_enable: 1_u32,
                                   src_color_blend_factor: VK::BLEND_FACTOR_ONE, src_alpha_blend_factor: VK::BLEND_FACTOR_ZERO,
                                   dst_color_blend_factor: VK::BLEND_FACTOR_ONE, dst_alpha_blend_factor: VK::BLEND_FACTOR_ONE,
                                   color_blend_op: VK::BLEND_OP_ADD, alpha_blend_op: VK::BLEND_OP_ADD, color_write_mask: 15_u32)
                               elsif alpha_mode.multiply?
                                 V::PipelineColorBlendAttachmentState.new(blend_enable: 1_u32,
                                   src_color_blend_factor: VK::BLEND_FACTOR_DST_COLOR, src_alpha_blend_factor: VK::BLEND_FACTOR_ZERO,
                                   dst_color_blend_factor: VK::BLEND_FACTOR_ZERO, dst_alpha_blend_factor: VK::BLEND_FACTOR_ONE,
                                   color_blend_op: VK::BLEND_OP_ADD, alpha_blend_op: VK::BLEND_OP_ADD, color_write_mask: 15_u32)
                               else
                                 V::PipelineColorBlendAttachmentState.new(blend_enable: alpha_mode.blend? ? 1_u32 : 0_u32,
                                   src_color_blend_factor: VK::BLEND_FACTOR_ONE, src_alpha_blend_factor: VK::BLEND_FACTOR_ONE,
                                   dst_color_blend_factor: VK::BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, dst_alpha_blend_factor: VK::BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                                   color_blend_op: VK::BLEND_OP_ADD, alpha_blend_op: VK::BLEND_OP_ADD, color_write_mask: 15_u32)
                               end
            pipeline = V::GraphicsPipelineCreateInfo.new(stages: stages, vertex_input_state: input, input_assembly_state: assembly,
              viewport_state: viewport, rasterization_state: raster, multisample_state: samples, depth_stencil_state: depth,
              color_blend_state: V::PipelineColorBlendStateCreateInfo.new(attachments: [blend_attachment]), dynamic_state: dynamic,
              layout: @layout_3d.not_nil!, render_pass: pass)
            builds[{format, vertex, custom, alpha_mode, depth_write, double_sided, flip_cull, sample_count, debug}] = handle.create_graphics_pipelines([pipeline]).first
          end
        end
      end
      @pipelines_3d.merge!(builds)
    end

    # Line rasterization for the wireframe view where the device has it.
    private def polygon_mode_3d(debug : DebugMode3D) : Int32
      debug.wireframe? && wireframe_3d? ? VK::POLYGON_MODE_LINE : VK::POLYGON_MODE_FILL
    end

    private def depth_3d(width : Int32, height : Int32) : Texture
      old = @depth_3d
      return old if old && old.width == width && old.height == height
      wait_pending_submits if old
      format = VK::FORMAT_D32_SFLOAT
      image = handle.create_image(V::ImageCreateInfo.new(image_type: VK::IMAGE_TYPE_2D, format: format,
        extent: V::Extent3D.new(width: width.to_u32, height: height.to_u32, depth: 1_u32), mip_levels: 1_u32, array_layers: 1_u32,
        samples: VK::SAMPLE_COUNT_1_BIT, tiling: VK::IMAGE_TILING_OPTIMAL,
        usage: VK::IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK::IMAGE_USAGE_SAMPLED_BIT | VK::IMAGE_USAGE_TRANSFER_SRC_BIT,
        sharing_mode: VK::SHARING_MODE_EXCLUSIVE, initial_layout: VK::IMAGE_LAYOUT_UNDEFINED))
      memory = allocate_memory(handle.get_image_memory_requirements(image), VK::MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
      handle.bind_image_memory(image, memory, 0_u64)
      range = V::ImageSubresourceRange.new(aspect_mask: VK::IMAGE_ASPECT_DEPTH_BIT, level_count: 1_u32, layer_count: 1_u32)
      view = handle.create_image_view(V::ImageViewCreateInfo.new(image: image, view_type: VK::IMAGE_VIEW_TYPE_2D, format: format, subresource_range: range))
      output = Texture.new(self, image, view, memory, width, height)
      old.try &.close
      @depth_3d = output
    end

    private def scene_depth_3d(width : Int32, height : Int32) : Texture
      old = @scene_depth_3d
      return old if old && old.width == width && old.height == height
      wait_pending_submits if old
      format = VK::FORMAT_D32_SFLOAT
      image = handle.create_image(V::ImageCreateInfo.new(image_type: VK::IMAGE_TYPE_2D, format: format,
        extent: V::Extent3D.new(width: width.to_u32, height: height.to_u32, depth: 1_u32), mip_levels: 1_u32, array_layers: 1_u32,
        samples: VK::SAMPLE_COUNT_1_BIT, tiling: VK::IMAGE_TILING_OPTIMAL,
        usage: VK::IMAGE_USAGE_SAMPLED_BIT | VK::IMAGE_USAGE_TRANSFER_DST_BIT,
        sharing_mode: VK::SHARING_MODE_EXCLUSIVE, initial_layout: VK::IMAGE_LAYOUT_UNDEFINED))
      memory = allocate_memory(handle.get_image_memory_requirements(image), VK::MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
      handle.bind_image_memory(image, memory, 0_u64)
      range = V::ImageSubresourceRange.new(aspect_mask: VK::IMAGE_ASPECT_DEPTH_BIT, level_count: 1_u32, layer_count: 1_u32)
      view = handle.create_image_view(V::ImageViewCreateInfo.new(image: image, view_type: VK::IMAGE_VIEW_TYPE_2D, format: format, subresource_range: range))
      output = Texture.new(self, image, view, memory, width, height)
      command do |cmd|
        barrier = V::ImageMemoryBarrier.new(src_access_mask: 0_u32, dst_access_mask: VK::ACCESS_SHADER_READ_BIT,
          old_layout: VK::IMAGE_LAYOUT_UNDEFINED, new_layout: VK::IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
          src_queue_family_index: VK::QUEUE_FAMILY_IGNORED, dst_queue_family_index: VK::QUEUE_FAMILY_IGNORED,
          image: image, subresource_range: range)
        cmd.pipeline_barrier(VK::PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK::PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0_u32,
          [] of V::MemoryBarrier, [] of V::BufferMemoryBarrier, [barrier])
      end
      old.try &.close
      @scene_depth_3d = output
    end

    private def copy_depth_3d(cmd : V::CommandBuffer, src : Texture, dst : Texture) : Nil
      range = V::ImageSubresourceRange.new(aspect_mask: VK::IMAGE_ASPECT_DEPTH_BIT, level_count: 1_u32, layer_count: 1_u32)
      layers = V::ImageSubresourceLayers.new(aspect_mask: VK::IMAGE_ASPECT_DEPTH_BIT, mip_level: 0_u32, layer_count: 1_u32)
      to_transfer = [
        V::ImageMemoryBarrier.new(src_access_mask: VK::ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK::ACCESS_SHADER_READ_BIT,
          dst_access_mask: VK::ACCESS_TRANSFER_READ_BIT,
          old_layout: VK::IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, new_layout: VK::IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
          src_queue_family_index: VK::QUEUE_FAMILY_IGNORED, dst_queue_family_index: VK::QUEUE_FAMILY_IGNORED,
          image: src.handle, subresource_range: range),
        V::ImageMemoryBarrier.new(src_access_mask: VK::ACCESS_SHADER_READ_BIT,
          dst_access_mask: VK::ACCESS_TRANSFER_WRITE_BIT,
          old_layout: VK::IMAGE_LAYOUT_UNDEFINED, new_layout: VK::IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
          src_queue_family_index: VK::QUEUE_FAMILY_IGNORED, dst_queue_family_index: VK::QUEUE_FAMILY_IGNORED,
          image: dst.handle, subresource_range: range),
      ]
      cmd.pipeline_barrier(VK::PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK::PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        VK::PIPELINE_STAGE_TRANSFER_BIT, 0_u32, [] of V::MemoryBarrier, [] of V::BufferMemoryBarrier, to_transfer)
      copy = V::ImageCopy.new(src_subresource: layers, dst_subresource: layers,
        extent: V::Extent3D.new(width: src.width.to_u32, height: src.height.to_u32, depth: 1_u32))
      cmd.copy_image(src.handle, VK::IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst.handle, VK::IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, [copy])
      to_read = [
        V::ImageMemoryBarrier.new(src_access_mask: VK::ACCESS_TRANSFER_READ_BIT,
          dst_access_mask: VK::ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK::ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
          old_layout: VK::IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, new_layout: VK::IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
          src_queue_family_index: VK::QUEUE_FAMILY_IGNORED, dst_queue_family_index: VK::QUEUE_FAMILY_IGNORED,
          image: src.handle, subresource_range: range),
        V::ImageMemoryBarrier.new(src_access_mask: VK::ACCESS_TRANSFER_WRITE_BIT,
          dst_access_mask: VK::ACCESS_SHADER_READ_BIT,
          old_layout: VK::IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, new_layout: VK::IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
          src_queue_family_index: VK::QUEUE_FAMILY_IGNORED, dst_queue_family_index: VK::QUEUE_FAMILY_IGNORED,
          image: dst.handle, subresource_range: range),
      ]
      cmd.pipeline_barrier(VK::PIPELINE_STAGE_TRANSFER_BIT,
        VK::PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK::PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0_u32,
        [] of V::MemoryBarrier, [] of V::BufferMemoryBarrier, to_read)
    end

    private def sampler_3d(sampler : Graphics::Sampler3D) : V::Sampler
      @samplers_3d[sampler] ||= begin
        min = sampler.min.linear? ? VK::FILTER_LINEAR : VK::FILTER_NEAREST
        mag = sampler.mag.linear? ? VK::FILTER_LINEAR : VK::FILTER_NEAREST
        anisotropy = sampler.anisotropy.to_f32.clamp(1_f32, max_anisotropy)
        # Without a mip filter, level 0 only; maxLod 0.25 (rather than 0)
        # keeps the min/mag choice when the two filters differ.
        min_lod, max_lod = if sampler.mipmapped?
                             {sampler.min_lod, sampler.max_lod}
                           else
                             {0_f32, sampler.min == sampler.mag ? 0_f32 : 0.25_f32}
                           end
        handle.create_sampler(V::SamplerCreateInfo.new(min_filter: min, mag_filter: mag, mipmap_mode: mipmap_mode(sampler.mip),
          address_mode_u: address_mode_3d(sampler.wrap_u), address_mode_v: address_mode_3d(sampler.wrap_v), address_mode_w: VK::SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
          mip_lod_bias: sampler.mipmapped? ? sampler.lod_bias : 0_f32, anisotropy_enable: anisotropy > 1 ? 1_u32 : 0_u32, max_anisotropy: anisotropy,
          min_lod: min_lod, max_lod: max_lod))
      end
    end

    private def address_mode_3d(wrap : Graphics::Wrap3D) : Int32
      case wrap
      in .clamp?  then VK::SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE
      in .repeat? then VK::SAMPLER_ADDRESS_MODE_REPEAT
      in .mirror? then VK::SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT
      end
    end

    private def close_3d
      @depth_3d.try &.close
      @depth_3d = nil
      @msaa_color_3d.try &.close
      @msaa_depth_3d.try &.close
      @msaa_color_3d = @msaa_depth_3d = nil
      @msaa_key_3d = nil
      @scene_depth_3d.try &.close
      @scene_depth_3d = nil
      @ssao_3d.try &.close
      @ssao_3d = nil
      @ssao_raw_pass_3d = nil
      @ssao_raw_pipeline_3d = nil
      @ssao_blur_pipelines_3d.clear
      @ssao_blur_layout_3d = nil
      @ssao_blur_bindings_3d = nil
      @zero_vertices_3d.try &.close
      @zero_vertices_3d = nil
      @pipelines_3d.clear
      @samplers_3d.clear
      @passes_3d.clear
      @edge_passes_3d.clear
      @edge_pipelines_3d.clear
      @edge_layout_3d = nil
      @edge_bindings_3d = nil
      @layout_3d = nil
      @bindings_3d = nil
    end
  end
end
