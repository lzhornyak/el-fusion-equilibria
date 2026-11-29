# The reference predictions use OpenBLAS's SkylakeX (AVX-512) kernels. Forcing them on a CPU without AVX-512 would
# crash (OpenBLAS does not check), so the pin is set only where AVX-512F is present.
if grep -qw avx512f /proc/cpuinfo 2>/dev/null; then export OPENBLAS_CORETYPE=SkylakeX; fi
