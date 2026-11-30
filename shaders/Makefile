GLSLANG ?= glslangValidator
GARNET_GRAPHICS_SHADERS ?= $(if $(wildcard ../../graphics/shaders),../../graphics/shaders,../lib/garnet-graphics/shaders)
all: shader.vert.spv shader.frag.spv mesh3d.vert.spv mesh3d.frag.spv edges3d.vert.spv edges3d.frag.spv ssao3d.frag.spv ssao3d_blur.frag.spv fixtures/soft_depth.frag.spv
%.spv: %
	$(GLSLANG) -I$(GARNET_GRAPHICS_SHADERS) -V --target-env vulkan1.1 -o $@ $<
mesh3d.frag.spv: $(GARNET_GRAPHICS_SHADERS)/physical3d.glsl
edges3d.frag.spv: $(GARNET_GRAPHICS_SHADERS)/edges3d.glsl
ssao3d.frag.spv: $(GARNET_GRAPHICS_SHADERS)/ssao3d.glsl
ssao3d_blur.frag.spv: $(GARNET_GRAPHICS_SHADERS)/ssao3d.glsl
clean:
	rm -f *.spv
.PHONY: all clean
