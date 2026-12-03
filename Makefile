# Based on the upstream makefile (thanks to Job Vranish,
# https://spin.atomicobject.com/2016/08/26/makefile-c-projects/).
#
# [CSC746] Changes:
#   - CXX, ARCH and extra flags can be overridden:   make CXX=CC        (Perlmutter)
#   - make USE_PAPI=1 builds nn_papi.out with hardware counters (module load papi first)
#   - separate build folders for the two binaries
#
#   make                 -> ./nn.out
#   make USE_PAPI=1      -> ./nn_papi.out
#   make clean

CXX ?= g++
ARCH ?= -march=native
CXXFLAGS ?= -O3 $(ARCH) -std=c++17 -fopenmp -Wall -Wno-sign-compare
LDFLAGS ?=
USE_PAPI ?= 0

ifeq ($(USE_PAPI),1)
TARGET_EXEC := nn_papi.out
BUILD_DIR := ./build/papi
CPPFLAGS_EXTRA := -DUSE_PAPI
LDLIBS := -lpapi
else
TARGET_EXEC := nn.out
BUILD_DIR := ./build/plain
CPPFLAGS_EXTRA :=
LDLIBS :=
endif

DRIVER := main.cpp
SRC_DIRS := ./src
HEADER_DIRS := ./lib

SRCS := $(wildcard $(SRC_DIRS)/*.cpp) $(DRIVER)
OBJS := $(SRCS:%=$(BUILD_DIR)/%.o)
DEPS := $(OBJS:.o=.d)
INC_FLAGS := $(addprefix -I,$(HEADER_DIRS))
CPPFLAGS := $(INC_FLAGS) -MMD -MP $(CPPFLAGS_EXTRA)

$(TARGET_EXEC): $(OBJS)
	$(CXX) $(CXXFLAGS) $(OBJS) -o $@ $(LDFLAGS) $(LDLIBS)

$(BUILD_DIR)/%.cpp.o: %.cpp
	mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

.PHONY: clean all

all: $(TARGET_EXEC)

clean:
	rm -rf ./build nn.out nn_papi.out

-include $(DEPS)
