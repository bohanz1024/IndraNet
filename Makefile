# Convenience commands for the CMake targets. Use make -j4 for parallel builds.
BUILD := build
METAL ?= 1
PYTHON ?= python3
PREFIX ?= /usr/local

# Re-read environment and command-line flags on each configure. A custom build
# type lets CXXFLAGS (including sanitizer builds) choose the optimization level.
export OBJCXXFLAGS ?= $(CXXFLAGS)
configure = cmake -G "Unix Makefiles" -S . -B "$1" -DTFI_METAL:BOOL=$(METAL) \
	-UTFI_BUILD_COMPILER -UCMAKE_CXX_FLAGS -UCMAKE_OBJCXX_FLAGS \
	-DCMAKE_BUILD_TYPE=$(if $(strip $(CXXFLAGS)),Custom,Release) $(CMAKE_ARGS)

# Serialize top-level requests. The generated Makefiles inherit make -j.
.NOTPARALLEL:
.PHONY: all configure test python bench install clean
all: configure
	$(MAKE) -C "$(BUILD)"

configure:
	$(call configure,$(BUILD))

# Keep the output paths used by the examples and CI as make targets.
tools := indra tfi_compile tfi_golden tfi_tests tfi_bench tfi_tune
.PHONY: $(addprefix $(BUILD)/,$(tools)) $(BUILD)/libtfi.a
$(addprefix $(BUILD)/,$(tools)): configure
	$(MAKE) -C "$(BUILD)" $(@F)

$(BUILD)/libtfi.a: configure
	$(MAKE) -C "$(BUILD)" tfi

test: $(BUILD)/tfi_tests
	"$<" $(if $(GROUPS),--group "$(GROUPS)") $(if $(FILTER),--filter "$(FILTER)")

bench: configure
	$(MAKE) -C "$(BUILD)" tfi_bench tfi_tune

python:
	$(call configure,$(BUILD)/python) -DTFI_PYTHON=ON -DTFI_BUILD_TOOLS=OFF \
		-DPython_EXECUTABLE="$$(command -v "$(PYTHON)")"
	$(MAKE) -C "$(BUILD)/python" _tfi

install: all
	cmake --install "$(BUILD)" --prefix "$(PREFIX)"

clean:
	if test -f "$(BUILD)/Makefile"; then $(MAKE) -C "$(BUILD)" clean; fi
	if test -f "$(BUILD)/python/Makefile"; then $(MAKE) -C "$(BUILD)/python" clean; fi
