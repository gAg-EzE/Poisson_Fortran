ifeq ($(origin FC),default)
FC = gfortran
endif
FFLAGS ?= -O3 -march=native -cpp -Wall -Wextra -J bin
# Do NOT add -ffast-math: it lets the compiler reorder floating-point
# operations and would blur the precision comparison.

all: bin/jacobi_fp64 bin/jacobi_fp32 bin/jacobi_mixed

bin/jacobi_fp64: src/jacobi_poisson.F90
	@mkdir -p bin
	$(FC) $(FFLAGS) $< -o $@

bin/jacobi_fp32: src/jacobi_poisson.F90
	@mkdir -p bin
	$(FC) $(FFLAGS) -DFP32 $< -o $@

bin/jacobi_mixed: src/jacobi_mixed.F90
	@mkdir -p bin
	$(FC) $(FFLAGS) $< -o $@

# ---- OpenACC (GPU) builds: need nvfortran (NVIDIA HPC SDK) and an NVIDIA GPU ----
# Correctness check without a GPU (host fallback, NOT a performance test):
#   make acc ACC_FC=gfortran ACC_FLAGS="-O3 -march=native -cpp -fopenacc -J bin"
ACC_FC    ?= nvfortran
ACC_FLAGS ?= -fast -acc -Minfo=accel -cpp -module bin

acc: bin/jacobi_fp64_acc bin/jacobi_fp32_acc

bin/jacobi_fp64_acc: src/jacobi_acc.F90
	@mkdir -p bin
	$(ACC_FC) $(ACC_FLAGS) $< -o $@

bin/jacobi_fp32_acc: src/jacobi_acc.F90
	@mkdir -p bin
	$(ACC_FC) $(ACC_FLAGS) -DFP32 $< -o $@

clean:
	rm -rf bin

.PHONY: all acc clean
