require "spec"
require "../src/garnet-renderer-vulkan"

describe "Vulkan 3D texture bindings" do
  it "reserves a descriptor for every texture the 3D programs declare" do
    bindings = Garnet::Graphics::Shaders::Mesh3D::BINDINGS
    expected = bindings.compact_map { |name, binding| binding.to_u32 unless name == "draw" }.sort!
    Garnet::Vulkan::Execution::Device::IMAGE_BINDINGS_3D.should eq(expected)
  end
end
