GLSLANG ?= glslangValidator
GARNET_GRAPHICS_SHADERS ?= $(if $(wildcard ../../graphics/shaders),../../graphics/shaders,../lib/garnet-graphics/shaders)
all: shader.vert.spv shader.frag.spv edges3d.vert.spv edges3d.frag.spv ssao3d.frag.spv ssao3d_blur.frag.spv
%.spv: %
	$(GLSLANG) -I$(GARNET_GRAPHICS_SHADERS) -V --target-env vulkan1.1 -o $@ $<
edges3d.frag.spv: $(GARNET_GRAPHICS_SHADERS)/edges3d.glsl
ssao3d.frag.spv: $(GARNET_GRAPHICS_SHADERS)/ssao3d.glsl
ssao3d_blur.frag.spv: $(GARNET_GRAPHICS_SHADERS)/ssao3d.glsl
clean:
	rm -f *.spv
.PHONY: all clean
