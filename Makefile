CXX      := g++
CXXFLAGS := -std=c++17 -Wall -Wextra -O3
DBGFLAGS := -std=c++17 -Wall -Wextra -g -fsanitize=address,undefined

# macOS: built-in Apple Accelerate (AMX/SIMD).
# Linux Intel/AMD: default OpenBLAS/LAPACKE, or pass `make USE_MKL=1` for Intel oneMKL.
UNAME_S := $(shell uname -s)
ifdef USE_MKL
  LAPACK_FLAGS := -DUSE_MKL -lmkl_rt
else ifeq ($(UNAME_S),Darwin)
  LAPACK_FLAGS := -DACCELERATE_NEW_LAPACK -framework Accelerate
else
  LAPACK_FLAGS := -llapacke -llapack -lblas
endif

LAPACKE_PREFIX = $(shell brew --prefix lapack 2>/dev/null)
LAPACKE_FLAGS  = $(if $(LAPACKE_PREFIX),-I$(LAPACKE_PREFIX)/include -L$(LAPACKE_PREFIX)/lib,) -llapacke -llapack -lblas

TESTS := test_csv_reader test_table test_stats test_linear test_logistic test_classification

.PHONY: all test mutate bench clean

all: lin lapacke

lin: lin.cpp src/*.h
	$(CXX) $(CXXFLAGS) lin.cpp $(LAPACK_FLAGS) -o lin

lapacke: lapacke.cpp src/*.h
	$(CXX) $(CXXFLAGS) lapacke.cpp $(LAPACKE_FLAGS) -o lapacke

# Catch-all: `make foo` compiles any new foo.cpp with standard flags.
%: %.cpp src/*.h
	$(CXX) $(CXXFLAGS) $< -o $@

test:
	@for t in $(TESTS); do \
		flags=""; [ "$$t" = "test_linear" ] && flags="$(LAPACK_FLAGS)"; \
		$(CXX) $(DBGFLAGS) test/$$t.cpp $$flags -o test/$$t && ./test/$$t || exit 1; \
	done

mutate:
	python3 test/mutate_all.py

bench:
	python3 benchmark/compare.py

clean:
	rm -rf lin lapacke *.dSYM $(addprefix test/,$(TESTS)) test/*.dSYM
