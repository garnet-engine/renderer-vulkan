module Garnet::Vulkan::Execution
  class Device
    @swapchain : V::SwapchainKHR?
    @extent = V::Extent2D.new
    @swap_images = [] of V::Image
    @finished = [] of V::Semaphore
    @acquired : V::Semaphore?
    @resize = false
    @vsync = true

    # Whether presentation waits for vertical blank (FIFO). Off picks MAILBOX,
    # then IMMEDIATE, when the surface supports them. Applies from the next
    # present by recreating the swapchain.
    def vsync? : Bool
      @vsync
    end

    # :ditto:
    def vsync=(value : Bool) : Bool
      @resize = true unless value == @vsync
      @vsync = value
    end

    def present(texture : Texture, width : Int32, height : Int32)
      check_resource(texture)
      raise Graphics::Error.new("Device has no presentation surface") unless @surface
      raise Graphics::Error.new("Presentation during a render pass") if @active
      return if width <= 0 || height <= 0
      if !@swapchain || @resize || @extent.width != width.to_u32 || @extent.height != height.to_u32
        recreate_swapchain(width.to_u32, height.to_u32)
      end
      swapchain = @swapchain.not_nil!
      acquired = handle.acquire_next_image_khr(swapchain, UInt64::MAX, @acquired)
      index = acquired.index
      @resize = true if acquired.suboptimal
      cmd = start_command
      image_barrier(cmd, texture, VK::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK::IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        VK::ACCESS_SHADER_READ_BIT, VK::ACCESS_TRANSFER_READ_BIT, VK::PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK::PIPELINE_STAGE_TRANSFER_BIT)
      barrier = V::ImageMemoryBarrier.new(old_layout: VK::IMAGE_LAYOUT_UNDEFINED, new_layout: VK::IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        dst_access_mask: VK::ACCESS_TRANSFER_WRITE_BIT, src_queue_family_index: VK::QUEUE_FAMILY_IGNORED, dst_queue_family_index: VK::QUEUE_FAMILY_IGNORED,
        image: @swap_images[index], subresource_range: color_range)
      cmd.pipeline_barrier(VK::PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK::PIPELINE_STAGE_TRANSFER_BIT, 0_u32, [] of V::MemoryBarrier, [] of V::BufferMemoryBarrier, [barrier])
      layers = V::ImageSubresourceLayers.new(aspect_mask: VK::IMAGE_ASPECT_COLOR_BIT, layer_count: 1_u32)
      blit = V::ImageBlit.new(src_subresource: layers, dst_subresource: layers,
        src_offsets: [V::Offset3D.new, V::Offset3D.new(x: texture.width, y: texture.height, z: 1)],
        dst_offsets: [V::Offset3D.new, V::Offset3D.new(x: @extent.width.to_i32, y: @extent.height.to_i32, z: 1)])
      cmd.blit_image(texture.handle, VK::IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, @swap_images[index], VK::IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, [blit], VK::FILTER_NEAREST)
      image_barrier(cmd, texture, VK::IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK::ACCESS_TRANSFER_READ_BIT, VK::ACCESS_SHADER_READ_BIT, VK::PIPELINE_STAGE_TRANSFER_BIT, VK::PIPELINE_STAGE_FRAGMENT_SHADER_BIT)
      barrier.src_access_mask = VK::ACCESS_TRANSFER_WRITE_BIT
      barrier.dst_access_mask = 0_u32
      barrier.old_layout = VK::IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
      barrier.new_layout = VK::IMAGE_LAYOUT_PRESENT_SRC_KHR
      cmd.pipeline_barrier(VK::PIPELINE_STAGE_TRANSFER_BIT, VK::PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0_u32, [] of V::MemoryBarrier, [] of V::BufferMemoryBarrier, [barrier])
      cmd.end_recording
      finished = @finished[index]
      queue.submit([V::SubmitInfo.new(wait_semaphores: [@acquired.not_nil!], wait_dst_stage_mask: [VK::PIPELINE_STAGE_TRANSFER_BIT], command_buffers: [cmd], signal_semaphores: [finished])])
      begin
        queue.present_khr(V::PresentInfoKHR.new(wait_semaphores: [finished], swapchains: [swapchain], image_indices: [index]))
      ensure
        wait_queue_idle(queue)
        settle_submits
      end
    rescue error : V::Error
      if error.code == VK::ERROR_OUT_OF_DATE_KHR || error.code == VK::SUBOPTIMAL_KHR
        @resize = true
      else
        raise error
      end
    end

    # Waits for the queue outside the garbage collector's view
    # (`GC_do_blocking`), so a collection on the World thread neither waits for
    # nor suspends a render thread parked on the GPU. Nothing inside touches
    # the GC heap.
    private def wait_queue_idle(queue : V::Queue) : Nil
      raw = queue.to_unsafe
      code = 0
      GCRuntime.blocking { code = VK.queue_wait_idle(raw) }
      V::Native.check(code, "vkQueueWaitIdle")
      queue.completed!
    end

    private def close_surface
      drop_swapchain
      @acquired.try(&.release)
      @acquired = nil
    end

    # FIFO is the only mode every surface must support.
    private def present_mode(surface : V::SurfaceKHR) : VK::PresentModeKHR
      return VK::PRESENT_MODE_FIFO_KHR if @vsync
      modes = physical.get_surface_present_modes_khr(surface)
      [VK::PRESENT_MODE_MAILBOX_KHR, VK::PRESENT_MODE_IMMEDIATE_KHR].find { |mode| modes.includes?(mode) } || VK::PRESENT_MODE_FIFO_KHR
    end

    private def drop_swapchain
      @finished.each(&.release)
      @finished.clear
      @swap_images.clear
      @swapchain.try(&.release)
      @swapchain = nil
    end

    private def recreate_swapchain(width : UInt32, height : UInt32)
      wait_pending_submits
      handle.wait_idle
      drop_swapchain
      surface = @surface.not_nil!
      caps = physical.get_surface_capabilities_khr(surface)
      raise Graphics::BackendError.new("Surface does not support transfer presentation") if caps.supported_usage_flags & VK::IMAGE_USAGE_TRANSFER_DST_BIT == 0
      formats = physical.get_surface_formats_khr(surface)
      selected = formats.find do |format|
        [VK::FORMAT_B8G8R8A8_SRGB, VK::FORMAT_R8G8B8A8_SRGB].includes?(format.format) && format.color_space == VK::COLOR_SPACE_SRGB_NONLINEAR_KHR
      end || raise Graphics::BackendError.new("Surface has no supported sRGB presentation format")
      properties = physical.get_format_properties(selected.format)
      raise Graphics::BackendError.new("Surface format cannot receive image blits") if properties.optimal_tiling_features & VK::FORMAT_FEATURE_BLIT_DST_BIT == 0
      extent = caps.current_extent
      if extent.width == UInt32::MAX
        extent = V::Extent2D.new(width: width.clamp(caps.min_image_extent.width, caps.max_image_extent.width), height: height.clamp(caps.min_image_extent.height, caps.max_image_extent.height))
      end
      raise Graphics::BackendError.new("Surface has zero drawable extent") if extent.width == 0 || extent.height == 0
      count = caps.min_image_count + 1
      count = ::Math.min(count, caps.max_image_count) if caps.max_image_count != 0
      composite = caps.supported_composite_alpha & (~caps.supported_composite_alpha &+ 1_u32)
      @swapchain = handle.create_swapchain_khr(V::SwapchainCreateInfoKHR.new(surface: surface, min_image_count: count, image_format: selected.format,
        image_color_space: selected.color_space, image_extent: extent, image_array_layers: 1_u32, image_usage: VK::IMAGE_USAGE_TRANSFER_DST_BIT,
        image_sharing_mode: VK::SHARING_MODE_EXCLUSIVE, pre_transform: caps.current_transform, composite_alpha: composite, present_mode: present_mode(surface), clipped: 1_u32))
      @swap_images = handle.get_swapchain_images_khr(@swapchain.not_nil!)
      @finished = @swap_images.map { handle.create_semaphore(V::SemaphoreCreateInfo.new) }
      @acquired ||= handle.create_semaphore(V::SemaphoreCreateInfo.new)
      @extent, @resize = extent, false
    end
  end
end
