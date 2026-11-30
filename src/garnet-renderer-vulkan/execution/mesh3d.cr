module Garnet::Vulkan::Execution
  class Device
    @passes_3d = {} of Graphics::ColorFormat => V::RenderPass
    @layout_3d : V::PipelineLayout?
    @bindings_3d : V::DescriptorSetLayout?
    @depth_3d : Texture?
    @scene_depth_3d : Texture?
    @pipelines_3d = {} of Tuple(Graphics::ColorFormat, Graphics::Fragment3D?, Graphics::Alpha3D, Bool, Bool, Bool, Bool) => V::Pipeline
    @samplers_3d = {} of Graphics::Sampler3D => V::Sampler
    @empty_skin_3d : Buffer?
    # Render passes of a frame with edge lines, by format and phase (see `#render_3d`).
    @edge_passes_3d = {} of Tuple(Graphics::ColorFormat, Int32) => V::RenderPass
    @edge_bindings_3d : V::DescriptorSetLayout?
    @edge_layout_3d : V::PipelineLayout?
    @edge_pipelines_3d = {} of Graphics::ColorFormat => V::Pipeline
    @ssao_3d : Texture?
    @ssao_raw_pass_3d : V::RenderPass?
    @ssao_raw_pipeline_3d : V::Pipeline?
    @ssao_blur_bindings_3d : V::DescriptorSetLayout?
    @ssao_blur_layout_3d : V::PipelineLayout?
    @ssao_blur_pipelines_3d = {} of Graphics::ColorFormat => V::Pipeline

    def empty_skin_3d : Buffer
      @empty_skin_3d ||= upload_buffer(Bytes.new(16, 0_u8))
    end

    # Encodes one 3D render pass, or with *edges* / *ssao* multiple passes:
    # opaque draws (0), optional raw SSAO into scratch (3), screen-space depth
    # overlays (1), then remaining outline/blended draws (2).
    def render_3d(frame : Graphics::Frame3D, batches : Int32, edges = false, ssao = false, scene_depth = false,
                  & : V::CommandBuffer, V::DescriptorPool, Array(Buffer), Int32 ->) : Texture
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
          @passes_3d[format] ||= make_3d_pass(format)
        else
          @edge_passes_3d[{format, phase}] ||= make_3d_pass(format, phase)
        end
      end
      output = allocate_texture(target.width, target.height, false, target: true, hdr: target.format.hdr?)
      depth = depth_3d(target.width, target.height)
      scene_depth_tex = scene_depth_3d(target.width, target.height)
      ao_texture = ssao ? ssao_texture_3d(target.width, target.height) : nil
      framebuffers = phases.map_with_index do |phase, index|
        views = case phase
                when 3 then [ao_texture.not_nil!.view]
                when 1 then [output.view]
                else        [output.view, depth.view]
                end
        handle.create_framebuffer(V::FramebufferCreateInfo.new(render_pass: passes[index], attachments: views,
          width: target.width.to_u32, height: target.height.to_u32, layers: 1_u32))
      end
      uniforms = [] of Buffer
      count = {batches.to_u32, 1_u32}.max + (edges ? 1_u32 : 0_u32) + (ssao ? 2_u32 : 0_u32)
      sizes = [
        V::DescriptorPoolSize.new(type: VK::DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, descriptor_count: count * 8),
        V::DescriptorPoolSize.new(type: VK::DESCRIPTOR_TYPE_UNIFORM_BUFFER, descriptor_count: count),
      ]
      descriptors = handle.create_descriptor_pool(V::DescriptorPoolCreateInfo.new(max_sets: count, pool_sizes: sizes))
      clear = frame.clear
      color = V::ClearColorValue.new(float32: [clear.red * clear.alpha, clear.green * clear.alpha, clear.blue * clear.alpha, clear.alpha])
      clears = [V::ClearValue.new(color: color), V::ClearValue.new(depth_stencil: V::ClearDepthStencilValue.new(depth: 1_f32))]
      area = V::Rect2D.new(extent: V::Extent2D.new(width: target.width.to_u32, height: target.height.to_u32))
      command do |cmd|
        phases.each_with_index do |phase, index|
          if phase == 2 && scene_depth
            copy_depth_3d(cmd, depth, scene_depth_tex)
          end
          cmd.begin_render_pass(V::RenderPassBeginInfo.new(render_pass: passes[index], framebuffer: framebuffers[index], render_area: area,
            clear_values: phase == 1 || phase == 3 ? clears[0, 1] : clears), VK::SUBPASS_CONTENTS_INLINE)
          cmd.set_viewport(0_u32, [V::Viewport.new(width: target.width.to_f32, height: target.height.to_f32, max_depth: 1_f32)])
          cmd.set_scissor(0_u32, [area])
          yield cmd, descriptors, uniforms, {phase, 0}.max
          cmd.end_render_pass
        end
      end
      output
    rescue error
      framebuffers.try &.each(&.release)
      framebuffers = nil
      output.try &.close
      raise error
    ensure
      framebuffers.try &.each(&.release)
      descriptors.try &.release
      uniforms.try &.each(&.close)
    end

    # Draws the edge lines in phase 1 of `#render_3d`: *values* are the
    # inverse view-projection, eye (w = depth step), settings, premultiplied
    # color and pixel size, as edges3d.frag declares them.
    def draw_edges_3d(cmd : V::CommandBuffer, descriptors : V::DescriptorPool, uniforms : Array(Buffer),
                      format : Graphics::ColorFormat, values : Array(Float32)) : Nil
      setup_edge_layout_3d unless @edge_layout_3d
      pipeline = @edge_pipelines_3d[format] ||= make_edge_pipeline_3d(format)
      set = handle.allocate_descriptor_sets(V::DescriptorSetAllocateInfo.new(descriptor_pool: descriptors,
        set_layouts: [@edge_bindings_3d.not_nil!])).first
      bytes = Bytes.new(values.to_unsafe.as(UInt8*), values.size * sizeof(Float32))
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

    private def make_edge_pipeline_3d(format : Graphics::ColorFormat) : V::Pipeline
      vertex = shader_module({{ read_file("#{__DIR__}/../../../shaders/edges3d.vert.spv") }}.to_slice)
      fragment = shader_module({{ read_file("#{__DIR__}/../../../shaders/edges3d.frag.spv") }}.to_slice)
      stages = [V::PipelineShaderStageCreateInfo.new(stage: VK::SHADER_STAGE_VERTEX_BIT, module: vertex, name: "main"),
                V::PipelineShaderStageCreateInfo.new(stage: VK::SHADER_STAGE_FRAGMENT_BIT, module: fragment, name: "main")]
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
        multisample_state: V::PipelineMultisampleStateCreateInfo.new(rasterization_samples: VK::SAMPLE_COUNT_1_BIT),
        color_blend_state: V::PipelineColorBlendStateCreateInfo.new(attachments: [blend]),
        dynamic_state: V::PipelineDynamicStateCreateInfo.new(dynamic_states: [VK::DYNAMIC_STATE_VIEWPORT, VK::DYNAMIC_STATE_SCISSOR]),
        layout: @edge_layout_3d.not_nil!, render_pass: @edge_passes_3d[{format, 1}])
      handle.create_graphics_pipelines([info]).first
    end

    def draw_ssao_raw_3d(cmd : V::CommandBuffer, descriptors : V::DescriptorPool, uniforms : Array(Buffer),
                         values : Array(Float32)) : Nil
      setup_edge_layout_3d unless @edge_layout_3d
      pipeline = @ssao_raw_pipeline_3d ||= make_ssao_raw_pipeline_3d
      set = handle.allocate_descriptor_sets(V::DescriptorSetAllocateInfo.new(descriptor_pool: descriptors,
        set_layouts: [@edge_bindings_3d.not_nil!])).first
      bytes = Bytes.new(values.to_unsafe.as(UInt8*), values.size * sizeof(Float32))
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
                          format : Graphics::ColorFormat, values : Array(Float32)) : Nil
      setup_ssao_blur_layout_3d unless @ssao_blur_layout_3d
      pipeline = @ssao_blur_pipelines_3d[format] ||= make_ssao_blur_pipeline_3d(format)
      set = handle.allocate_descriptor_sets(V::DescriptorSetAllocateInfo.new(descriptor_pool: descriptors,
        set_layouts: [@ssao_blur_bindings_3d.not_nil!])).first
      bytes = Bytes.new(values.to_unsafe.as(UInt8*), values.size * sizeof(Float32))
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
      vertex = shader_module({{ read_file("#{__DIR__}/../../../shaders/edges3d.vert.spv") }}.to_slice)
      fragment = shader_module({{ read_file("#{__DIR__}/../../../shaders/ssao3d.frag.spv") }}.to_slice)
      stages = [V::PipelineShaderStageCreateInfo.new(stage: VK::SHADER_STAGE_VERTEX_BIT, module: vertex, name: "main"),
                V::PipelineShaderStageCreateInfo.new(stage: VK::SHADER_STAGE_FRAGMENT_BIT, module: fragment, name: "main")]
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

    private def make_ssao_blur_pipeline_3d(format : Graphics::ColorFormat) : V::Pipeline
      vertex = shader_module({{ read_file("#{__DIR__}/../../../shaders/edges3d.vert.spv") }}.to_slice)
      fragment = shader_module({{ read_file("#{__DIR__}/../../../shaders/ssao3d_blur.frag.spv") }}.to_slice)
      stages = [V::PipelineShaderStageCreateInfo.new(stage: VK::SHADER_STAGE_VERTEX_BIT, module: vertex, name: "main"),
                V::PipelineShaderStageCreateInfo.new(stage: VK::SHADER_STAGE_FRAGMENT_BIT, module: fragment, name: "main")]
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
        multisample_state: V::PipelineMultisampleStateCreateInfo.new(rasterization_samples: VK::SAMPLE_COUNT_1_BIT),
        color_blend_state: V::PipelineColorBlendStateCreateInfo.new(attachments: [blend]),
        dynamic_state: V::PipelineDynamicStateCreateInfo.new(dynamic_states: [VK::DYNAMIC_STATE_VIEWPORT, VK::DYNAMIC_STATE_SCISSOR]),
        layout: @ssao_blur_layout_3d.not_nil!, render_pass: @edge_passes_3d[{format, 1}])
      handle.create_graphics_pipelines([info]).first
    end

    private def ssao_texture_3d(width : Int32, height : Int32) : Texture
      old = @ssao_3d
      return old if old && old.width == width && old.height == height
      output = allocate_texture(width, height, false, target: true)
      old.try &.close
      @ssao_3d = output
    end

    def draw_3d(cmd : V::CommandBuffer, descriptors : V::DescriptorPool, uniforms : Array(Buffer),
                batch : Graphics::DrawBatch3D, view_projection : Garnet::Math::Mat4,
                positions : Buffer, indices : Buffer, uvs : Buffer?, normals : Buffer?, texture : Texture, premultiplied : Bool,
                lighting : Array(Float32), probe : Array(Float32), spots : Array(Float32), shadow : Texture, shadow_uniforms : Array(Float32), output : Graphics::Output3D,
                joints : Buffer, weights : Buffer, maps : Array(Tuple(Texture, Graphics::Sampler3D)), format : Graphics::ColorFormat,
                specular : Texture, bound_shadows : Array(Float32),
                outline : Tuple(Float32, Float32, Float32, Float32) = {0_f32, 0_f32, 0_f32, 0_f32},
                clip_plane : StaticArray(Float32, 4) = StaticArray[0_f32, 0_f32, 0_f32, 0_f32],
                flip_cull : Bool = false,
                inverse_view_projection : Garnet::Math::Mat4 = Garnet::Math::Mat4.identity,
                scene_depth_params : StaticArray(Float32, 4) = StaticArray[0_f32, 0_f32, 0_f32, -1_f32],
                cascade_shadows : Array(Float32) = Array(Float32).new(60, 0_f32),
                scene_env : StaticArray(Float32, 8) = StaticArray(Float32, 8).new(0_f32)) : Nil
      draw = batch.draw
      material = draw.material
      layout = @layout_3d.not_nil!
      set = handle.allocate_descriptor_sets(V::DescriptorSetAllocateInfo.new(descriptor_pool: descriptors,
        set_layouts: [@bindings_3d.not_nil!])).first
      models = batch.transforms.flat_map(&.to_a)
      models.concat(Array(Float32).new((Graphics::DrawBatch3D::MAX_INSTANCES - batch.size) * 16, 0_f32))
      tint = material.tint
      skin = draw.skin
      palette = skin.try(&.packed_matrices) || [] of Float32
      palette.concat(Array(Float32).new(Graphics::SkinPose3D::MAX_JOINTS * 16 - palette.size, 0_f32))
      data = view_projection.to_a + models + [tint.red, tint.green, tint.blue, tint.alpha,
                                              material.alpha.value.to_f32, material.cutoff, material.unlit? ? 1_f32 : 0_f32, 0_f32,
                                              uvs ? 1_f32 : 0_f32, normals ? 1_f32 : 0_f32, premultiplied ? 1_f32 : 0_f32, skin ? 1_f32 : 0_f32] +
             material.uv_transform.to_a + lighting + material.parameters.to_a + shadow_uniforms + palette + material.physical_uniforms.to_a + probe + spots + bound_shadows +
             [outline[0], outline[1], outline[2], outline[3], clip_plane[0], clip_plane[1], clip_plane[2], clip_plane[3]] +
             inverse_view_projection.to_a + scene_depth_params.to_a + cascade_shadows + scene_env.to_a
      bytes = Bytes.new(data.to_unsafe.as(UInt8*), data.size * sizeof(Float32))
      buffer = allocate_buffer(bytes.size.to_u64, VK::BUFFER_USAGE_UNIFORM_BUFFER_BIT, host: true)
      uniforms << buffer
      copy_host(buffer, bytes, write: true)
      image = V::DescriptorImageInfo.new(sampler: sampler_3d(material.sampler.for_levels(texture.levels)), image_view: texture.view,
        image_layout: VK::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
      write = V::WriteDescriptorSet.new(dst_set: set, descriptor_type: VK::DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, image_info: [image])
      shadow_image = V::DescriptorImageInfo.new(sampler: nearest, image_view: shadow.view, image_layout: VK::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
      shadow_write = V::WriteDescriptorSet.new(dst_set: set, dst_binding: 1_u32,
        descriptor_type: VK::DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, image_info: [shadow_image])
      uniform = V::WriteDescriptorSet.new(dst_set: set, dst_binding: 2_u32, descriptor_type: VK::DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        buffer_info: [V::DescriptorBufferInfo.new(buffer: buffer.handle, range: bytes.size.to_u64)])
      specular_info = V::DescriptorImageInfo.new(sampler: sampler_3d(Graphics::Sampler3D.new(wrap_u: :repeat)),
        image_view: specular.view, image_layout: VK::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
      specular_write = V::WriteDescriptorSet.new(dst_set: set, dst_binding: 7_u32,
        descriptor_type: VK::DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, image_info: [specular_info])
      scene_depth_info = V::DescriptorImageInfo.new(sampler: nearest, image_view: @scene_depth_3d.not_nil!.view,
        image_layout: VK::IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL)
      scene_depth_write = V::WriteDescriptorSet.new(dst_set: set, dst_binding: 8_u32,
        descriptor_type: VK::DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, image_info: [scene_depth_info])
      writes = [write, shadow_write, uniform, specular_write, scene_depth_write]
      maps.each_with_index do |(map, settings), index|
        info = V::DescriptorImageInfo.new(sampler: sampler_3d(settings.for_levels(map.levels)), image_view: map.view,
          image_layout: VK::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
        writes << V::WriteDescriptorSet.new(dst_set: set, dst_binding: (index + 3).to_u32,
          descriptor_type: VK::DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, image_info: [info])
      end
      handle.update_descriptor_sets(writes, [] of V::CopyDescriptorSet)
      program = output.color? ? material.program : nil
      alpha_key = material.alpha.translucent? ? material.alpha : Graphics::Alpha3D::Opaque
      key = {format, program, alpha_key, material.depth_write?, material.double_sided?, !skin.nil?, flip_cull}
      setup_pipelines_3d(@passes_3d[format] ||= make_3d_pass(format), format, program, flip_cull) unless @pipelines_3d.has_key?(key)
      cmd.bind_pipeline(VK::PIPELINE_BIND_POINT_GRAPHICS, @pipelines_3d[key])
      cmd.bind_descriptor_sets(VK::PIPELINE_BIND_POINT_GRAPHICS, layout, 0_u32, [set], [] of UInt32)
      cmd.bind_vertex_buffers(0_u32, [positions.handle, (uvs || positions).handle, (normals || positions).handle, joints.handle, weights.handle],
        [0_u64, 0_u64, 0_u64, 0_u64, 0_u64])
      cmd.bind_index_buffer(indices.handle, 0_u64, VK::INDEX_TYPE_UINT32)
      cmd.draw_indexed(draw.mesh.indices.size.to_u32, batch.size.to_u32, 0_u32, 0, 0_u32)
    end

    # The 3D render pass, or with *phase* 0, 1 or 2 one of the three passes
    # of a frame with edge lines: 0 clears and keeps depth readable, 1 loads
    # color without depth, 2 loads both and hands the color on for sampling.
    private def make_3d_pass(format : Graphics::ColorFormat, phase = -1) : V::RenderPass
      native = format.hdr? ? VK::FORMAT_R16G16B16A16_SFLOAT : VK::FORMAT_R8G8B8A8_UNORM
      if format.hdr?
        required = VK::FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK::FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT |
                   VK::FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK::FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT
        features = physical.get_format_properties(native).optimal_tiling_features
        raise ArgumentError.new("Vulkan device lacks blendable RGBA16F targets") unless features & required == required
      end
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
      deps = [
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
      handle.create_render_pass(V::RenderPassCreateInfo.new(attachments: [color, depth], subpasses: [subpass], dependencies: deps))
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
      (3_u32..8_u32).each do |binding|
        bindings << V::DescriptorSetLayoutBinding.new(binding: binding, descriptor_type: VK::DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
          descriptor_count: 1_u32, stage_flags: VK::SHADER_STAGE_FRAGMENT_BIT)
      end
      @bindings_3d = handle.create_descriptor_set_layout(V::DescriptorSetLayoutCreateInfo.new(bindings: bindings))
      @layout_3d = handle.create_pipeline_layout(V::PipelineLayoutCreateInfo.new(set_layouts: [@bindings_3d.not_nil!]))
    rescue error
      close_3d
      raise error
    end

    private def setup_pipelines_3d(pass, format : Graphics::ColorFormat, custom : Graphics::Fragment3D? = nil, flip_cull : Bool = false)
      vertex = shader_module({{ read_file("#{__DIR__}/../../../shaders/mesh3d.vert.spv") }}.to_slice)
      source = if custom
                 custom.spirv || raise ArgumentError.new("Material requires a SPIR-V shader artifact")
               else
                 {{ read_file("#{__DIR__}/../../../shaders/mesh3d.frag.spv") }}.to_slice
               end
      fragment = shader_module(source)
      stages = [V::PipelineShaderStageCreateInfo.new(stage: VK::SHADER_STAGE_VERTEX_BIT, module: vertex, name: "main"),
                V::PipelineShaderStageCreateInfo.new(stage: VK::SHADER_STAGE_FRAGMENT_BIT, module: fragment, name: "main")]
      formats = [VK::FORMAT_R32G32B32_SFLOAT, VK::FORMAT_R32G32_SFLOAT, VK::FORMAT_R32G32B32_SFLOAT,
                 VK::FORMAT_R32G32B32A32_SFLOAT, VK::FORMAT_R32G32B32A32_SFLOAT]
      va = formats.map_with_index { |format, i| V::VertexInputAttributeDescription.new(location: i.to_u32, binding: i.to_u32, format: format) }
      assembly = V::PipelineInputAssemblyStateCreateInfo.new(topology: VK::PRIMITIVE_TOPOLOGY_TRIANGLE_LIST)
      viewport = V::PipelineViewportStateCreateInfo.new(viewport_count: 1_u32, scissor_count: 1_u32)
      samples = V::PipelineMultisampleStateCreateInfo.new(rasterization_samples: VK::SAMPLE_COUNT_1_BIT)
      dynamic = V::PipelineDynamicStateCreateInfo.new(dynamic_states: [VK::DYNAMIC_STATE_VIEWPORT, VK::DYNAMIC_STATE_SCISSOR])
      builds = {} of Tuple(Graphics::ColorFormat, Graphics::Fragment3D?, Graphics::Alpha3D, Bool, Bool, Bool, Bool) => V::Pipeline
      front_face = flip_cull ? VK::FRONT_FACE_CLOCKWISE : VK::FRONT_FACE_COUNTER_CLOCKWISE
      {false, true}.each do |skin|
        vb = [12_u32, 8_u32, 12_u32, skin ? 16_u32 : 0_u32, skin ? 16_u32 : 0_u32]
          .map_with_index { |stride, i| V::VertexInputBindingDescription.new(binding: i.to_u32, stride: stride) }
        input = V::PipelineVertexInputStateCreateInfo.new(vertex_binding_descriptions: vb, vertex_attribute_descriptions: va)
        {Graphics::Alpha3D::Opaque, Graphics::Alpha3D::Blend, Graphics::Alpha3D::Additive}.each do |alpha_mode|
          {false, true}.each do |depth_write|
            {false, true}.each do |double_sided|
              raster = V::PipelineRasterizationStateCreateInfo.new(polygon_mode: VK::POLYGON_MODE_FILL,
                cull_mode: double_sided ? VK::CULL_MODE_NONE : VK::CULL_MODE_BACK_BIT, front_face: front_face, line_width: 1_f32)
              depth = V::PipelineDepthStencilStateCreateInfo.new(depth_test_enable: 1_u32, depth_write_enable: depth_write ? 1_u32 : 0_u32, depth_compare_op: VK::COMPARE_OP_LESS)
              blend_attachment = if alpha_mode.additive?
                                   V::PipelineColorBlendAttachmentState.new(blend_enable: 1_u32,
                                     src_color_blend_factor: VK::BLEND_FACTOR_ONE, src_alpha_blend_factor: VK::BLEND_FACTOR_ZERO,
                                     dst_color_blend_factor: VK::BLEND_FACTOR_ONE, dst_alpha_blend_factor: VK::BLEND_FACTOR_ONE,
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
              builds[{format, custom, alpha_mode, depth_write, double_sided, skin, flip_cull}] = handle.create_graphics_pipelines([pipeline]).first
            end
          end
        end
      end
      @pipelines_3d.merge!(builds)
    end

    private def depth_3d(width : Int32, height : Int32) : Texture
      old = @depth_3d
      return old if old && old.width == width && old.height == height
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
      @scene_depth_3d.try &.close
      @scene_depth_3d = nil
      @ssao_3d.try &.close
      @ssao_3d = nil
      @ssao_raw_pass_3d = nil
      @ssao_raw_pipeline_3d = nil
      @ssao_blur_pipelines_3d.clear
      @ssao_blur_layout_3d = nil
      @ssao_blur_bindings_3d = nil
      @empty_skin_3d.try &.close
      @empty_skin_3d = nil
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
