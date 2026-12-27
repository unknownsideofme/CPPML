CXX      := g++
CXXFLAGS := -std=c++17 -Wall -Wextra -O3
DBGFLAGS := -std=c++17 -Wall -Wextra -g -fsanitize=address,undefined

# Auto-detect Homebrew keg-only LAPACK on macOS; fall back to system libs on Linux.
LAPACK_PREFIX := $(shell brew --prefix lapack 2>/dev/null)
ifneq ($(LAPACK_PREFIX),)
  LAPACK_FLAGS := -I$(LAPACK_PREFIX)/include -L$(LAPACK_PREFIX)/lib -llapacke -llapack -lblas
else
  LAPACK_FLAGS := -llapacke -llapack -lblas
endif

TESTS := test_csv_reader test_table test_stats test_linear

.PHONY: all test mutate bench clean

all: lin lapacke

lin: lin.cpp src/*.h
	$(CXX) $(CXXFLAGS) lin.cpp $(LAPACK_FLAGS) -o lin

lapacke: lapacke.cpp src/*.h
	$(CXX) $(CXXFLAGS) lapacke.cpp $(LAPACK_FLAGS) -o lapacke

# Catch-all: `make foo` compiles any new foo.cpp with all flags + LAPACK.
%: %.cpp src/*.h
	$(CXX) $(CXXFLAGS) $< $(LAPACK_FLAGS) -o $@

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
