.PHONY: build clean run depend check_update pull_update submit format help
.SUFFIXES: .o
.SECONDARY:

# Recursive Wildcard
rwildcard=$(foreach d,$(wildcard $(1:=/*)),$(call rwildcard,$d,$2) $(filter $(subst *,%,$2),$d))

# --- OS Detection and Configuration ---
ifeq ($(OS),Windows_NT)
	# Windows Settings
	EXT = .exe
	CC = g++
	# Static linking is often needed on Windows to avoid missing DLL errors
	CC_PLATFORM_FLAGS = -static-libgcc -static-libstdc++ -fstack-protector
else
	# Linux Settings
	EXT =
	CC = g++
	CC_PLATFORM_FLAGS =
endif

# --- Configuration ---
DEBUG ?= true
SIMD ?= false
BDIR = build
BIN = $(BDIR)
SDIR = src
EXE = $(BIN)/ml$(EXT)
EXE_DEBUG = $(BIN)/ml_debug$(EXT)

# Compiler Flags
CC_STD = -lstdc++ -Wall -Werror -pedantic -std=c++17
CC_DEBUG_FLAGS_BASE = -g -Og
CC_OPT_FLAGS = -O3 -fno-tree-pre
CC_SIMD_FLAGS = -march=native

# Combine Flags
CC_ALL = $(CC_STD) $(CC_PLATFORM_FLAGS)
CC_FLAGS = $(CC_ALL) $(CC_OPT_FLAGS) $(if $(filter $(SIMD), true), $(CC_SIMD_FLAGS),)
CC_DEBUG_FLAGS = $(CC_ALL) $(CC_DEBUG_FLAGS_BASE) $(if $(filter $(SIMD), true), $(CC_SIMD_FLAGS),)
CC_FLAGS_END = -pthread

INC = -Iinc

# --- File Discovery ---
SOURCE_FILES = $(call rwildcard, $(SDIR), *.cpp) $(call rwildcard, $(SDIR), *.c)
HEADER_FILES = $(call rwildcard, $(SDIR), *.h)  $(call rwildcard, $(SDIR), *.hpp)

# Object Files
_OBJS = $(patsubst %.cpp, %.o, $(SOURCE_FILES))
OBJS = $(patsubst $(SDIR)/%, $(BDIR)/%, $(_OBJS))

_OBJS_DEBUG = $(patsubst %.cpp, %_debug.o, $(SOURCE_FILES))
OBJS_DEBUG = $(patsubst $(SDIR)/%, $(BDIR)/%, $(_OBJS_DEBUG))

# --- Rules ---

all: build

update: check_update pull_update

submit: check_update format build zip

# Build Targets
build: dir_struct $(EXE)
rebuild: clean build
build_debug: dir_struct $(EXE_DEBUG)
redebug: clean build_debug

# Linking
$(EXE): $(OBJS)
	$(CC) $(CC_FLAGS) $(OBJS) -o $@ $(CC_FLAGS_END)

$(EXE_DEBUG): $(OBJS_DEBUG)
	$(CC) $(CC_DEBUG_FLAGS) $(OBJS_DEBUG) -o $@ $(CC_FLAGS_END)

# Compilation
$(BDIR)/%.o: $(SDIR)/%.cpp
	@mkdir -p $(dir $@)
	$(CC) $(CC_FLAGS) -c $(INC) -o $@ $<

$(BDIR)/%_debug.o: $(SDIR)/%.cpp
	@mkdir -p $(dir $@)
	$(CC) $(CC_DEBUG_FLAGS) -c $(INC) -o $@ $<

# Utilities
check_update:
	@git remote add framework-upstream https://git.ece.iastate.edu/dwyer/cpre487-587-lab2.git >/dev/null 2>&1 || true
	@git fetch upstream

pull_update:
	@git pull --no-rebase framework-upstream master

zip:
	zip -9 -x Makefile -x "*.o" -r Submission.zip .

format:
	@clang-format -i --verbose -Werror -style=file $(SOURCE_FILES) $(HEADER_FILES)

clean:
	@echo "Cleaning build directory..."
	@rm -rf $(BDIR)
	@rm -f Submission.zip

dir_struct:
	@mkdir -p $(BDIR)

help:
	@echo "487/587 ML Framework Help:"
	@echo ""
	@echo "Usage: make <target> [params]"
	@echo ""
	@echo "Targets:"
	@echo "  build         Builds the framework (default)"
	@echo "  rebuild       Performs a 'clean' then 'build'"
	@echo "  build_debug   Same as 'build', but with debug info and no optimization"
	@echo "  redebug       Performs a 'clean' then 'debug' build"
	@echo "  clean         Cleans all build artifacts"
	@echo "  format        Formats all source files"
	@echo "  update        Checks for and pulls framework updates"
	@echo "  submit        Zips directory for submission"
	@echo "  help          Shows this help message"