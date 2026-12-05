module Garnet::Vulkan::Execution
  class Device
    private def setup_instance(requested : Array(String))
      available = V.enumerate_instance_extension_properties.map(&.extension_name)
      requested.each { |name| raise Graphics::BackendError.new("Missing Vulkan instance extension: #{name}") unless available.includes?(name) }
      extensions = requested.dup
      flags = 0_u32
      if available.includes?("VK_KHR_portability_enumeration")
        extensions << "VK_KHR_portability_enumeration" unless extensions.includes?("VK_KHR_portability_enumeration")
        flags = VK::INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR
      end
      # Vulkan 1.2 is the highest version the renderer uses (for depth
      # resolves); 1.1 devices still qualify and skip 1.2 features.
      app = V::ApplicationInfo.new(application_name: "Crystal Vulkan", api_version: (1_u32 << 22) | (2_u32 << 12))
      @instance = V.create_instance(V::InstanceCreateInfo.new(application_info: app, flags: flags, enabled_extension_names: extensions))
    end

    private def setup_device
      instance.physical_devices.each do |candidate|
        props = candidate.get_properties
        next if props.api_version < (1_u32 << 22) | (1_u32 << 12)
        candidate.queue_families.each_with_index do |family, index|
          next if family.queue_flags & VK::QUEUE_GRAPHICS_BIT == 0
          if surface = @surface
            next if candidate.get_surface_support_khr(index.to_u32, surface) == 0
          end
          @physical = candidate
          @family = index.to_u32
          @timestamp_bits = family.timestamp_valid_bits
          break
        end
        break if @physical
      end
      raise Graphics::BackendError.new("No Vulkan 1.1 graphics device available") unless @physical
      @properties = physical.get_properties
      @depth_resolve_3d = @properties.api_version >= (1_u32 << 22) | (2_u32 << 12)
      @memory = physical.get_memory_properties
      [VK::FORMAT_R8G8B8A8_UNORM, VK::FORMAT_R8G8B8A8_SRGB].each do |format|
        properties = physical.get_format_properties(format)
        required = VK::FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK::FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT | VK::FORMAT_FEATURE_TRANSFER_SRC_BIT | VK::FORMAT_FEATURE_TRANSFER_DST_BIT
        required |= VK::FORMAT_FEATURE_BLIT_SRC_BIT if @surface
        required |= VK::FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK::FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT if format == VK::FORMAT_R8G8B8A8_UNORM
        raise Graphics::BackendError.new("Vulkan device lacks the RGBA8 graphics profile") unless properties.optimal_tiling_features & required == required
      end
      blit = VK::FORMAT_FEATURE_BLIT_SRC_BIT | VK::FORMAT_FEATURE_BLIT_DST_BIT | VK::FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT
      @blit_mipmaps = {VK::FORMAT_R8G8B8A8_UNORM, VK::FORMAT_R8G8B8A8_SRGB}.map do |format|
        physical.get_format_properties(format).optimal_tiling_features & blit == blit
      end
      supported = physical.get_features
      features = V::PhysicalDeviceFeatures.new(
        sampler_anisotropy: supported.sampler_anisotropy != 0 ? 1_u32 : 0_u32,
        texture_compression_bc: supported.texture_compression_bc != 0 ? 1_u32 : 0_u32,
        texture_compression_astc_ldr: supported.texture_compression_astc_ldr != 0 ? 1_u32 : 0_u32,
        fill_mode_non_solid: supported.fill_mode_non_solid != 0 ? 1_u32 : 0_u32)
      @wireframe_3d = supported.fill_mode_non_solid != 0
      if supported.sampler_anisotropy != 0
        @max_anisotropy = {@properties.limits.max_sampler_anisotropy, 1_f32}.max
      end
      @texture_formats = detect_texture_formats(supported.texture_compression_bc != 0, supported.texture_compression_astc_ldr != 0)
      available = physical.extension_properties.map(&.extension_name)
      extensions = [] of String
      extensions << "VK_KHR_portability_subset" if available.includes?("VK_KHR_portability_subset")
      if @surface
        raise Graphics::BackendError.new("Vulkan device lacks swapchains") unless available.includes?("VK_KHR_swapchain")
        extensions << "VK_KHR_swapchain"
      end
      queue_info = V::DeviceQueueCreateInfo.new(queue_family_index: @family, queue_priorities: [1_f32])
      @handle = physical.create_device(V::DeviceCreateInfo.new(queue_create_infos: [queue_info], enabled_extension_names: extensions, enabled_features: features))
      @queue = handle.queue(@family)
      @pool = handle.create_command_pool(V::CommandPoolCreateInfo.new(queue_family_index: @family, flags: VK::COMMAND_POOL_CREATE_TRANSIENT_BIT))
      setup_pipeline
      sampler = V::SamplerCreateInfo.new(min_filter: VK::FILTER_NEAREST, mag_filter: VK::FILTER_NEAREST, mipmap_mode: VK::SAMPLER_MIPMAP_MODE_NEAREST,
        address_mode_u: VK::SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, address_mode_v: VK::SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, address_mode_w: VK::SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE)
      @nearest = handle.create_sampler(sampler)
      sampler.min_filter = sampler.mag_filter = VK::FILTER_LINEAR
      @linear = handle.create_sampler(sampler)
    end

    # The precomputed texture formats the device samples with linear
    # filtering (UNORM and sRGB variants both), given whether the BC and
    # ASTC LDR compression features exist.
    private def detect_texture_formats(bc : Bool, astc : Bool) : Set(Graphics::TextureFormat)
      required = VK::FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK::FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT | VK::FORMAT_FEATURE_TRANSFER_DST_BIT
      formats = Set(Graphics::TextureFormat).new
      Graphics::TextureFormat.each do |format|
        next if (format.bc? && !bc) || (format.astc? && !astc)
        variants = [Graphics::ColorSpace::Linear, Graphics::ColorSpace::SRGB].map { |space| Graphics::KTX2.vk_format(format, space) }.uniq!
        formats << format if variants.all? { |variant| physical.get_format_properties(variant).optimal_tiling_features & required == required }
      end
      formats
    end

    private def shader_module(bytes : Bytes) : V::ShaderModule
      words = Array(UInt32).new(bytes.size // 4) { |i| IO::ByteFormat::LittleEndian.decode(UInt32, bytes[i * 4, 4]) }
      handle.create_shader_module(V::ShaderModuleCreateInfo.new(code: words))
    end

    private def make_2d_pass(format : Graphics::ColorFormat) : V::RenderPass
      native = Device.vk_color_format(format)
      if format.hdr?
        required = VK::FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK::FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT |
                   VK::FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK::FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT
        features = physical.get_format_properties(native).optimal_tiling_features
        raise ArgumentError.new("Vulkan device lacks blendable #{format} targets") unless features & required == required
      end
      attachment = V::AttachmentDescription.new(format: native, samples: VK::SAMPLE_COUNT_1_BIT,
        load_op: VK::ATTACHMENT_LOAD_OP_CLEAR, store_op: VK::ATTACHMENT_STORE_OP_STORE,
        stencil_load_op: VK::ATTACHMENT_LOAD_OP_DONT_CARE, stencil_store_op: VK::ATTACHMENT_STORE_OP_DONT_CARE,
        initial_layout: VK::IMAGE_LAYOUT_UNDEFINED, final_layout: VK::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
      reference = V::AttachmentReference.new(layout: VK::IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)
      subpass = V::SubpassDescription.new(pipeline_bind_point: VK::PIPELINE_BIND_POINT_GRAPHICS,
        color_attachments: [reference])
      deps = [
        V::SubpassDependency.new(src_subpass: VK::SUBPASS_EXTERNAL, dst_subpass: 0_u32,
          src_stage_mask: VK::PIPELINE_STAGE_TOP_OF_PIPE_BIT, dst_stage_mask: VK::PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
          dst_access_mask: VK::ACCESS_COLOR_ATTACHMENT_WRITE_BIT),
        V::SubpassDependency.new(src_subpass: 0_u32, dst_subpass: VK::SUBPASS_EXTERNAL,
          src_stage_mask: VK::PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
          dst_stage_mask: VK::PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK::PIPELINE_STAGE_VERTEX_SHADER_BIT | VK::PIPELINE_STAGE_TRANSFER_BIT,
          src_access_mask: VK::ACCESS_COLOR_ATTACHMENT_WRITE_BIT, dst_access_mask: VK::ACCESS_SHADER_READ_BIT | VK::ACCESS_TRANSFER_READ_BIT),
      ]
      handle.create_render_pass(V::RenderPassCreateInfo.new(attachments: [attachment], subpasses: [subpass], dependencies: deps))
    end

    private def pass_2d(format : Graphics::ColorFormat) : V::RenderPass
      @passes[format] ||= make_2d_pass(format)
    end

    private def pipeline_2d(format : Graphics::ColorFormat, fragment : Graphics::Draw2DStage, mode : Graphics::DirectBlend) : V::Pipeline
      @pipelines[{format, fragment, mode}]? || begin
        setup_2d_pipelines(format, fragment)
        @pipelines[{format, fragment, mode}]
      end
    end

    # Builds the pipelines of 2D stage *fragment* for *format*, one per
    # blend mode, all paired with `DRAW2D_VERTEX` over the one layout.
    private def setup_2d_pipelines(format : Graphics::ColorFormat, fragment_stage : Graphics::Draw2DStage) : Nil
      render_pass = pass_2d(format)
      vertex_entry = Graphics::Shaders::Draw2D::DRAW2D_VERTEX
      fragment_entry = fragment_stage.is_a?(Graphics::Fragment2D) ? fragment_stage : fragment_stage.shader
      vertex = shader_module(vertex_entry.spirv)
      fragment = shader_module(fragment_entry.spirv)
      stages = [
        V::PipelineShaderStageCreateInfo.new(stage: VK::SHADER_STAGE_VERTEX_BIT, module: vertex, name: vertex_entry.name),
        V::PipelineShaderStageCreateInfo.new(stage: VK::SHADER_STAGE_FRAGMENT_BIT, module: fragment, name: fragment_entry.name),
      ]
      vb = [
        V::VertexInputBindingDescription.new(binding: 0_u32, stride: 8_u32, input_rate: VK::VERTEX_INPUT_RATE_VERTEX),
        V::VertexInputBindingDescription.new(binding: 1_u32, stride: 8_u32, input_rate: VK::VERTEX_INPUT_RATE_VERTEX),
      ]
      va = [
        V::VertexInputAttributeDescription.new(location: 0_u32, binding: 0_u32, format: VK::FORMAT_R32G32_SFLOAT),
        V::VertexInputAttributeDescription.new(location: 1_u32, binding: 1_u32, format: VK::FORMAT_R32G32_SFLOAT),
      ]
      input = V::PipelineVertexInputStateCreateInfo.new(vertex_binding_descriptions: vb,
        vertex_attribute_descriptions: va)
      assembly = V::PipelineInputAssemblyStateCreateInfo.new(topology: VK::PRIMITIVE_TOPOLOGY_TRIANGLE_LIST)
      viewport = V::PipelineViewportStateCreateInfo.new(viewport_count: 1_u32, scissor_count: 1_u32)
      raster = V::PipelineRasterizationStateCreateInfo.new(polygon_mode: VK::POLYGON_MODE_FILL, cull_mode: VK::CULL_MODE_NONE, front_face: VK::FRONT_FACE_COUNTER_CLOCKWISE, line_width: 1_f32)
      samples = V::PipelineMultisampleStateCreateInfo.new(rasterization_samples: VK::SAMPLE_COUNT_1_BIT)
      blend = V::PipelineColorBlendAttachmentState.new(blend_enable: 1_u32,
        src_color_blend_factor: VK::BLEND_FACTOR_ONE, src_alpha_blend_factor: VK::BLEND_FACTOR_ONE,
        dst_color_blend_factor: VK::BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, dst_alpha_blend_factor: VK::BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        color_blend_op: VK::BLEND_OP_ADD, alpha_blend_op: VK::BLEND_OP_ADD, color_write_mask: 15_u32)
      blending = V::PipelineColorBlendStateCreateInfo.new(attachments: [blend])
      states = [VK::DYNAMIC_STATE_VIEWPORT, VK::DYNAMIC_STATE_SCISSOR]
      dynamic = V::PipelineDynamicStateCreateInfo.new(dynamic_states: states)
      pipeline = V::GraphicsPipelineCreateInfo.new(stages: stages, vertex_input_state: input,
        input_assembly_state: assembly, viewport_state: viewport, rasterization_state: raster,
        multisample_state: samples, color_blend_state: blending, dynamic_state: dynamic,
        layout: self.layout, render_pass: render_pass)
      Graphics::DirectBlend.each do |mode|
        blend.src_color_blend_factor = mode.multiply? ? VK::BLEND_FACTOR_DST_COLOR : VK::BLEND_FACTOR_ONE
        blend.dst_color_blend_factor = case mode
                                       when .additive? then VK::BLEND_FACTOR_ONE
                                       when .screen?   then VK::BLEND_FACTOR_ONE_MINUS_SRC_COLOR
                                       else                 VK::BLEND_FACTOR_ONE_MINUS_SRC_ALPHA
                                       end
        blend.dst_alpha_blend_factor = mode.additive? ? VK::BLEND_FACTOR_ONE : VK::BLEND_FACTOR_ONE_MINUS_SRC_ALPHA
        pipeline.color_blend_state = V::PipelineColorBlendStateCreateInfo.new(attachments: [blend])
        @pipelines[{format, fragment_stage, mode}] = handle.create_graphics_pipelines([pipeline]).first
      end
    end

    private def setup_pipeline
      @pass = pass_2d(Graphics::ColorFormat::RGBA8)
      # The bindings of `Graphics::Shaders::Draw2D` (shared by every 2D
      # fragment stage): image, mask, the Draw2D block (read by both stages),
      # the vertex tint and the fragment stage's own parameter block.
      both = VK::SHADER_STAGE_VERTEX_BIT | VK::SHADER_STAGE_FRAGMENT_BIT
      bindings = V::DescriptorSetLayoutCreateInfo.new(bindings: [
        V::DescriptorSetLayoutBinding.new(binding: 0_u32, descriptor_type: VK::DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, descriptor_count: 1_u32, stage_flags: VK::SHADER_STAGE_FRAGMENT_BIT),
        V::DescriptorSetLayoutBinding.new(binding: 1_u32, descriptor_type: VK::DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, descriptor_count: 1_u32, stage_flags: VK::SHADER_STAGE_FRAGMENT_BIT),
        V::DescriptorSetLayoutBinding.new(binding: 2_u32, descriptor_type: VK::DESCRIPTOR_TYPE_UNIFORM_BUFFER, descriptor_count: 1_u32, stage_flags: both),
        V::DescriptorSetLayoutBinding.new(binding: 3_u32, descriptor_type: VK::DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, descriptor_count: 1_u32, stage_flags: VK::SHADER_STAGE_VERTEX_BIT),
        V::DescriptorSetLayoutBinding.new(binding: PARAMS_BINDING_2D, descriptor_type: VK::DESCRIPTOR_TYPE_UNIFORM_BUFFER, descriptor_count: 1_u32, stage_flags: VK::SHADER_STAGE_FRAGMENT_BIT),
        V::DescriptorSetLayoutBinding.new(binding: AUX_BINDING_2D, descriptor_type: VK::DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, descriptor_count: 1_u32, stage_flags: VK::SHADER_STAGE_FRAGMENT_BIT),
      ])
      @bindings = handle.create_descriptor_set_layout(bindings)
      layout = V::PipelineLayoutCreateInfo.new(set_layouts: [self.bindings])
      @layout = handle.create_pipeline_layout(layout)
      setup_2d_pipelines(Graphics::ColorFormat::RGBA8, Graphics::Draw2DFragment::Draw)
    end
  end
end
