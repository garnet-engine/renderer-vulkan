module Garnet::Vulkan::Execution
  # Per-pass GPU timestamps in one query pool, ring-buffered over
  # `FRAMES` frames of `QUERIES` queries each.
  #
  # A pass reserves its queries in the current frame (`#reserve`), which
  # resets them in its command buffer, writes timestamps into them, and names
  # its intervals with `#add`. `#end_frame` closes the frame and reads every
  # closed frame whose results are back, without waiting: a frame still
  # pending when its slot comes round again is dropped.
  class GpuTimer
    FRAMES  =   5
    QUERIES = 256

    # :nodoc:
    # One frame's slot in the pool: its named intervals (pairs of query
    # indices) and how many queries it has handed out.
    class Slot
      getter passes = [] of Tuple(String, Array(Tuple(Int32, Int32)))
      property used = 0
      property? pending = false
      property anchor_cpu_ns : Int64 = 0_i64

      def clear : Nil
        @passes.clear
        @used = 0
        @pending = false
        @anchor_cpu_ns = 0_i64
      end
    end

    getter pool : V::QueryPool
    @slots : Array(Slot)
    @current = 0
    # Slot indices of closed frames awaiting results, oldest first.
    @pending = Deque(Int32).new

    # *period* is the device's `timestampPeriod` (nanoseconds per tick) and
    # *valid_bits* its queue family's `timestampValidBits`.
    def initialize(@device : V::Device, @period : Float64, valid_bits : UInt32)
      @slots = Array(Slot).new(FRAMES) { Slot.new }
      @mask = valid_bits >= 64 ? UInt64::MAX : (1_u64 << valid_bits) - 1
      @pool = @device.create_query_pool(V::QueryPoolCreateInfo.new(query_type: VK::QUERY_TYPE_TIMESTAMP,
        query_count: (FRAMES * QUERIES).to_u32))
    end

    # Reserves *count* consecutive queries of the current frame and resets
    # them in *cmd*, outside any render pass. Returns the first query, or
    # `nil` when the frame has no room left (that pass goes unmeasured).
    def reserve(cmd : V::CommandBuffer, count : Int32) : Int32?
      slot = @slots[@current]
      return if slot.used + count > QUERIES
      slot.anchor_cpu_ns = Crystal::System::Time.ticks.to_i64! if slot.used == 0
      first = @current * QUERIES + slot.used
      slot.used += count
      cmd.reset_query_pool(@pool, first.to_u32, count.to_u32)
      first
    end

    # Writes a timestamp into *query* once every earlier command in *cmd*
    # has finished.
    def stamp(cmd : V::CommandBuffer, query : Int32) : Nil
      cmd.write_timestamp(VK::PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, @pool, query.to_u32)
    end

    # Names a pass of the current frame, measured over the summed
    # *intervals* (start and end queries).
    def add(name : String, intervals : Array(Tuple(Int32, Int32))) : Nil
      @slots[@current].passes << {name, intervals} unless intervals.empty?
    end

    # Closes the current frame (when it measured anything), then yields the
    # passes of each closed frame whose results are available, oldest first.
    def end_frame(& : Array(Graphics::GPUPassTiming) ->) : Nil
      slot = @slots[@current]
      if slot.passes.empty?
        slot.clear
      else
        slot.pending = true
        @pending << @current
        @current = (@current + 1) % FRAMES
        # Its queries are about to be reset: drop a frame whose results never came.
        if @slots[@current].pending?
          @pending.delete(@current)
        end
        @slots[@current].clear
      end
      while index = @pending.first?
        passes = resolve(index) || break
        @pending.shift
        @slots[index].pending = false
        yield passes
      end
    end

    # Releases the query pool.
    def close : Nil
      @pool.release
    end

    # The passes of the closed frame in slot *index*, or `nil` while any of
    # its timestamps is unavailable.
    private def resolve(index : Int32) : Array(Graphics::GPUPassTiming)?
      slot = @slots[index]
      ticks = Slice(UInt64).new(slot.used)
      code = VK.get_query_pool_results(@device.to_unsafe, @pool.to_unsafe, (index * QUERIES).to_u32, slot.used.to_u32,
        ticks.bytesize, ticks.to_unsafe.as(Void*), 8_u64, VK::QUERY_RESULT_64_BIT)
      return if code == VK::NOT_READY
      V::Native.check(code, "vkGetQueryPoolResults")
      base = index * QUERIES
      first_tick = ticks.empty? ? 0_u64 : ticks[0]
      slot.passes.map do |name, intervals|
        elapsed = intervals.sum(0_u64) { |start, finish| (ticks[finish - base] &- ticks[start - base]) & @mask }
        start_ns = if slot.anchor_cpu_ns > 0 && (first_pair = intervals.first?)
                     offset_ticks = (ticks[first_pair[0] - base] &- first_tick) & @mask
                     slot.anchor_cpu_ns + (offset_ticks.to_f64 * @period).to_i64
                   end
        Graphics::GPUPassTiming.new(name, elapsed.to_f64 * @period / 1_000_000.0, start_ns: start_ns)
      end
    end
  end

  class Device
    # The graphics queue family's `timestampValidBits`; 0 without timestamps.
    @timestamp_bits = 0_u32
    @timer : GpuTimer?

    # Whether the graphics queue writes timestamps. A family with nonzero
    # `timestampValidBits` supports them (`timestampComputeAndGraphics`
    # promises that for every graphics family).
    def timestamps? : Bool
      @timestamp_bits > 0 && @properties.limits.timestamp_period > 0
    end

    # Whether this device presents to a surface.
    def presents? : Bool
      !@surface.nil?
    end

    # Whether passes are being timed (see `#timer`).
    def timing? : Bool
      !@timer.nil?
    end

    # The pass timer, created on first use. Only called while timings are on.
    def timer : GpuTimer
      check
      raise Graphics::Error.new("Vulkan device lacks timestamp queries") unless timestamps?
      @timer ||= GpuTimer.new(handle, @properties.limits.timestamp_period.to_f64, @timestamp_bits)
    end

    # Ends the timed frame, yielding each resolved frame's passes.
    def end_timing_frame(& : Array(Graphics::GPUPassTiming) ->) : Nil
      @timer.try &.end_frame { |passes| yield passes }
    end

    # Stops timing and frees the query pool after waiting for pending submits.
    def stop_timing : Nil
      wait_pending_submits if @handle
      @timer.try &.close
      @timer = nil
    end
  end

  # Records the named intervals of one command buffer's passes into queries
  # reserved up front (resetting happens outside render passes).
  # :nodoc:
  class PassClock
    @intervals = {} of String => Array(Tuple(Int32, Int32))

    def initialize(@timer : GpuTimer, @cmd : V::CommandBuffer, @next : Int32)
    end

    # Brackets the commands the block records with a pair of timestamps
    # counted towards *name*.
    def time(name : String, &) : Nil
      start = @next
      @next += 2
      @timer.stamp(@cmd, start)
      yield
      @timer.stamp(@cmd, start + 1)
      (@intervals[name] ||= [] of Tuple(Int32, Int32)) << {start, start + 1}
    end

    # Hands the passes to the timer, in the order they first ran.
    def finish : Nil
      @intervals.each { |name, intervals| @timer.add(name, intervals) }
    end
  end
end
