require "spec"
require "garnet-renderer-vulkan"
require "garnet-renderer-gl"
require "garnet-platform-glfw"
require "garnet-graphics-testing"

describe "OpenGL / Vulkan primitive parity" do
  it "renders the same rotated atlas, tint, filtering, transform and nested GPU output" do
    Garnet::Platform::GLFWHost.open(32, 24, "Backend parity", visible: false) do |_host|
      gl = Garnet::OpenGL::Renderer.new
      vulkan = Garnet::Vulkan::Renderer.new
      begin
        draws = Garnet::Graphics::Testing.draws
        target = Garnet::Graphics::RenderTarget.new(32, 24)
        gl_output = gl.render(draws, target)
        vulkan_output = vulkan.render(draws, target)
        assert_pixels_close(gl.readback(gl_output), vulkan.readback(vulkan_output))
        # Each backend samples its own output, without CPU readback/re-upload.
        gl_nested = gl.render([Garnet::Graphics::Draw.new(Garnet::Graphics::Testing.quad,
          Garnet::Graphics::Material.new(Garnet::Graphics::TextureRegion.new(gl_output)))], target)
        vulkan_nested = vulkan.render([Garnet::Graphics::Draw.new(Garnet::Graphics::Testing.quad,
          Garnet::Graphics::Material.new(Garnet::Graphics::TextureRegion.new(vulkan_output)))], target)
        assert_pixels_close(gl.readback(gl_nested), vulkan.readback(vulkan_nested))
        expect_raises(Garnet::Graphics::IncompatibleDevice) { gl_output.to_gpu(vulkan) }
        expect_raises(Garnet::Graphics::IncompatibleDevice) { vulkan_output.to_gpu(gl) }
      ensure
        vulkan.close
        gl.close
      end
    end
  end
end

private def assert_pixels_close(a, b)
  left = Garnet::Graphics::Testing.bytes(a)
  right = Garnet::Graphics::Testing.bytes(b)
  left.size.should eq(right.size)
  # Fixed-point sRGB/filter/blend rounding may differ by a channel unit.
  maximum = left.zip(right).max_of { |x, y| (x.to_i - y.to_i).abs }
  maximum.should be <= 2
end
