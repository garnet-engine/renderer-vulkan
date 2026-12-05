module Garnet::Vulkan::Execution
  abstract class Resource
    getter device : Device
    @released = false

    def initialize(@device)
    end

    def closed? : Bool
      @released || device.closed?
    end

    abstract def close
  end

  class Buffer < Resource
    getter size : UInt64
    getter handle : V::Buffer
    getter memory : V::DeviceMemory

    def initialize(device, @handle, @memory, @size)
      super(device)
    end

    def close
      return if @released
      @released = true
      device.retire(@handle, @memory)
    end

    # :nodoc:
    def release_now : Nil
      return if @released
      @released = true
      @handle.release
      @memory.release
    end
  end

  class Texture < Resource
    getter width : Int32
    getter height : Int32
    getter handle : V::Image
    getter view : V::ImageView
    getter memory : V::DeviceMemory
    # Allocated mip levels; the view covers all of them.
    getter levels : Int32

    def initialize(device, @handle, @view, @memory, @width, @height, @levels = 1)
      super(device)
    end

    def close
      return if @released
      @released = true
      device.retire(@view, @handle, @memory)
    end
  end
end
