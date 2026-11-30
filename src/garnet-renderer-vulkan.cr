require "vulkan"
require "garnet-graphics"
require "garnet-jobs"
require "weak_ref"

module Garnet::Vulkan::Execution
  alias VK = LibVulkan
  alias V = ::Vulkan
end

require "./garnet-renderer-vulkan/execution/*"
require "./garnet-renderer-vulkan/renderer"
require "./garnet-renderer-vulkan/mesh3d"
