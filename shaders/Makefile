GLSLANG ?= glslangValidator
all: shader.vert.spv shader.frag.spv
%.spv: %
	$(GLSLANG) -V --target-env vulkan1.1 -o $@ $<
clean:
	rm -f *.spv
.PHONY: all clean
