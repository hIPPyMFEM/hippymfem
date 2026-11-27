#!/bin/bash
# PyMFEM 4.8.0.1 with MPI, MFEM and hypre built for CUDA (sm_120: RTX PRO 6000 Blackwell) and hypre's
# 64-bit global indices (HYPRE_BigInt = long long, mixedint), for hypre solves on the cards with spaces
# past 2^31 unknowns.
#
# It is build_pymfem_mixedint.sh (hypre MIXEDINT, swig -DHYPRE_MIXEDINT) with the CUDA patches of
# $HM_REPO/tools/build_pymfem_cuda.sh that this PyMFEM still needs:
#   - nvcc compiles MFEM's .cpp files and is not the mpicxx wrapper: MPI's include directories go into
#     CMAKE_CUDA_FLAGS (and CUDAFLAGS for hypre);
#   - hypre sets its CUDA architecture from HYPRE_CUDA_SM (70 unless given), not CMAKE_CUDA_ARCHITECTURES.
# CUDA is the cuda/13.3.0 module (the cluster has no 12.x toolkit); JAX and CuPy in the venv's base use
# CUDA 12.9 from pip, so a process then holds two CUDA runtimes on the same driver context
# (verify_pymfem_cuda.py checks that they work together).
# Only the parallel wrappers (no-serial): nvcc compiles every MFEM source as CUDA, and MFEM's kernel files
# take 20-40 min each, so a second (serial) MFEM doubles a build of hours.
# Output: wheel in ~/hippymfem_nexus/wheelhouse_cuda_mixedint, venv ~/envs/hippymfem-cuda-mixedint
# layered on the JAX 0.11.2 environment.
set -euo pipefail
source ~/hippymfem_nexus/env.sh
module load cuda/13.3.0
export CUDA_HOME=$(dirname "$(dirname "$(command -v nvcc)")")
export OMPI_MCA_mtl=^ofi
ARCH=${CUDA_ARCH:-120}
HERE=~/hippymfem_nexus/pymfem_cuda_mixedint
SRC=$HERE/mfem-4.8.0.1
WH=~/hippymfem_nexus/wheelhouse_cuda_mixedint
VENV=~/envs/hippymfem-cuda-mixedint
export TMPDIR=/storage/scratch/$USER/hippymfem_runs/tmp; mkdir -p "$TMPDIR"
echo "nvcc: $(nvcc --version | tail -1); host: $(g++ --version | head -1); mpicxx: $(command -v mpicxx); arch sm_$ARCH"
mkdir -p "$HERE"; cd "$HERE"
# SKIP_EXT=1 (with RESUME=1) skips hypre, metis and MFEM, whose installs the build tree keeps, and runs SWIG and the
# wrappers only.  RESUME=1 keeps the source tree and its build directories (make then compiles only what is missing: MFEM's
# kernel files take hours under nvcc, and a job that ran out of time need not start over)
if [ "${RESUME:-0}" = 1 ] && [ -d "$SRC" ]; then
  echo "resume: keeping $SRC"
  export PYMFEM_KEEP_SOURCES=1
else
  rm -rf "$SRC"; curl -fsSL "https://files.pythonhosted.org/packages/source/m/mfem/mfem-4.8.0.1.tar.gz" | tar -xz
fi
python "$HM_REPO/tools/patch_pymfem.py" "$SRC"
# hypre 2.32.0 fetched here (PyMFEM's build downloads it only when external/hypre is missing), so that its
# sources can be patched for CUDA 13 below
mkdir -p "$SRC/external"
if [ ! -d "$SRC/external/hypre" ]; then
  curl -fsSL https://github.com/hypre-space/hypre/archive/v2.32.0.tar.gz | tar -xz -C "$SRC/external"
  mv "$SRC/external/hypre-2.32.0" "$SRC/external/hypre"
fi
python - "$SRC" <<'EOF'
import os, sys
src = sys.argv[1]
# hypre: 64-bit global indices, and its own CUDA architecture
p = os.path.join(src, "_build_system", "build_hypre.py")
s = open(p).read()
old = "    cmake('..', **cmake_opts)\n"
new = ("    # 64-bit global indices (HYPRE_BigInt), 32-bit local ones: spaces past 2^31 unknowns\n"
       "    cmake_opts['DHYPRE_ENABLE_MIXEDINT'] = 'ON'\n"
       "    # Euclid passes HYPRE_Int pointers where the mixed-int API takes HYPRE_BigInt ones; GCC 14\n"
       "    # makes that an error.  Euclid is not supported with mixed int and nothing here calls it\n"
       "    cmake_opts['DCMAKE_C_FLAGS'] = '-fPIC -Wno-error=incompatible-pointer-types'\n" + old)
if "incompatible-pointer-types" not in s:
    assert s.count(old) == 1, "build_hypre.py changed"
    s = s.replace(old, new)
old = "            cmake_opts['DCMAKE_CUDA_ARCHITECTURES'] = bglb.cuda_arch\n"
if "DHYPRE_CUDA_SM" not in s:
    assert s.count(old) == 1, "build_hypre.py does not set CMAKE_CUDA_ARCHITECTURES as expected"
    # CUDA 13's Thrust and libcu++ need C++17; hypre 2.32 compiles its CUDA as C++11 unless told
    s = s.replace(old, old + "            cmake_opts['DHYPRE_CUDA_SM'] = bglb.cuda_arch\n"
                  "            cmake_opts['DCMAKE_CUDA_STANDARD'] = '17'\n"
                  "            cmake_opts['DCMAKE_CXX_STANDARD'] = '17'\n")
open(p, "w").write(s)
# SWIG: the parallel wrappers must see HYPRE_MIXEDINT
p = os.path.join(src, "_build_system", "build_pymfem.py")
s = open(p).read()
old = "               '-I' + get_mpi4py_inc()]\n"
new = "               '-I' + get_mpi4py_inc(),\n               '-DHYPRE_MIXEDINT']\n"
if "-DHYPRE_MIXEDINT" not in s:
    assert s.count(old) == 1, "build_pymfem.py changed"
    open(p, "w").write(s.replace(old, new))
# MFEM: MPI's include directories for nvcc
p = os.path.join(src, "_build_system", "build_mfem.py")
s = open(p).read()
old = """    if bglb.enable_cuda:
        cmake_opts['DMFEM_USE_CUDA'] = '1'
        if bglb.cuda_arch != '':
            cmake_opts['DCMAKE_CUDA_ARCHITECTURES'] = bglb.cuda_arch"""
new = old + """
        # nvcc compiles every .cpp when CUDA is on and is not the mpicxx wrapper cmake was given
        import subprocess as _sp
        _inc = _sp.run([os.environ.get('MPICXX', 'mpicxx'), '-showme:incdirs'], capture_output=True,
                       text=True).stdout.split()
        cmake_opts['DCMAKE_CUDA_FLAGS'] = ' '.join('-I' + d for d in _inc) + ' -allow-unsupported-compiler'
        cmake_opts['DCMAKE_CUDA_STANDARD'] = '17'"""
if "_sp.run" not in s:
    assert s.count(old) == 1, "build_mfem.py changed"
    s = s.replace(old, new)
    if "\nimport os\n" not in s and not s.startswith("import os"):
        s = "import os\n" + s
    open(p, "w").write(s)
# hypre 2.32's unified-memory prefetch calls cudaMemPrefetchAsync(ptr, size, device, stream); CUDA 13 takes a
# cudaMemLocation and flags
p = os.path.join(src, "external", "hypre", "src", "utilities", "memory.c")
s = open(p).read()
old_d = """      HYPRE_CUDA_CALL( cudaMemPrefetchAsync(ptr, size, hypre_HandleDevice(hypre_handle()),
                                            hypre_HandleComputeStream(hypre_handle())) );"""
new_d = """#if CUDART_VERSION >= 13000
      {
         cudaMemLocation loc;
         loc.type = cudaMemLocationTypeDevice;
         loc.id = hypre_HandleDevice(hypre_handle());
         HYPRE_CUDA_CALL( cudaMemPrefetchAsync(ptr, size, loc, 0, hypre_HandleComputeStream(hypre_handle())) );
      }
#else
""" + old_d + """
#endif"""
old_h = """      HYPRE_CUDA_CALL( cudaMemPrefetchAsync(ptr, size, cudaCpuDeviceId,
                                            hypre_HandleComputeStream(hypre_handle())) );"""
new_h = """#if CUDART_VERSION >= 13000
      {
         cudaMemLocation loc;
         loc.type = cudaMemLocationTypeHost;
         loc.id = 0;
         HYPRE_CUDA_CALL( cudaMemPrefetchAsync(ptr, size, loc, 0, hypre_HandleComputeStream(hypre_handle())) );
      }
#else
""" + old_h + """
#endif"""
if "cudaMemLocationTypeHost" not in s:
    assert s.count(old_d) == 1 and s.count(old_h) == 1, "memory.c changed"
    open(p, "w").write(s.replace(old_d, new_d).replace(old_h, new_h))
# no-serial skips the serial wrappers only: PyMFEM still compiles a serial MFEM whenever it builds MFEM, and
# under nvcc that is an hour more
p = os.path.join(src, "_build_system", "build_config.py")
s = open(p).read()
old = "        bglb.build_mfem = True\n        bglb.build_mfemp = bglb.build_parallel\n"
new = "        bglb.build_mfem = bglb.build_serial\n        bglb.build_mfemp = bglb.build_parallel\n"
if old in s:
    open(p, "w").write(s.replace(old, new))
else:
    assert new in s, "build_config.py changed"
# MFEM's heaviest kernel files (TMOP, batched LOR, convection EA) take hours each in nvcc at full optimization
# (over 2.5 h on Nexus, 2026-11-26); their device code is not used here, so they get -O1 in cicc and ptxas
p = os.path.join(src, "external", "mfem", "CMakeLists.txt")
if os.path.exists(p):
    s = open(p).read()
    old = "  set_source_files_properties(${SOURCES} PROPERTIES LANGUAGE CUDA)\n"
    new = old + ("  foreach(_slow fem/integ/bilininteg_convection_ea.cpp fem/lor/lor_batched.cpp fem/tmop/tmop_pa_h3s.cpp)\n"
                 "    set_property(SOURCE ${PROJECT_SOURCE_DIR}/${_slow} APPEND PROPERTY COMPILE_OPTIONS -Xptxas=-O1 -Xcicc=-O1)\n"
                 "  endforeach()\n")
    if "_slow" not in s:
        assert s.count(old) == 1, "mfem CMakeLists.txt changed"
        open(p, "w").write(s.replace(old, new))
# With PYMFEM_KEEP_SOURCES set (RESUME=1), an existing clone of a dependency is used as it is: PyMFEM would check
# out master, pull and check out the release again, which rewrites every file that differs between them and makes
# make recompile them (and would refuse over the CMakeLists.txt edit above)
p = os.path.join(src, "_build_system", "build_utils.py")
s = open(p).read()
old = "    cwd = os.getcwd()\n    repo_xxx = os.path.join(extdir, xxx)\n    if os.path.exists(repo_xxx):\n"
new = ("    cwd = os.getcwd()\n    repo_xxx = os.path.join(extdir, xxx)\n"
       "    if os.path.exists(repo_xxx) and os.environ.get('PYMFEM_KEEP_SOURCES'):\n"
       "        print('keeping the existing clone of ' + xxx)\n        return\n"
       "    if os.path.exists(repo_xxx):\n")
if "PYMFEM_KEEP_SOURCES" not in s:
    assert s.count(old) == 1, "build_utils.gitclone changed"
    open(p, "w").write(s.replace(old, new))
# MFEM's examples: patch_pymfem.py turns them off only where PyMFEM had examples and miniapps both on; 4.8.0.1 has
# examples on and miniapps off, so they stayed on, and under CUDA the parallel examples do not link (no MPI on the
# CUDA link line) besides costing nvcc time
p = os.path.join(src, "_build_system", "build_mfem.py")
s = open(p).read()
old = "                  'DMFEM_ENABLE_EXAMPLES': '1',\n"
if old in s:
    open(p, "w").write(s.replace(old, "                  'DMFEM_ENABLE_EXAMPLES': '0',\n"))
# SWIG's serial pass (lininteg.i and bilininteg.i, whose Python the integrator lists are generated from) runs even
# without the serial wrappers and reads the serial MFEM's headers: without a serial MFEM it reads the parallel one's
p = os.path.join(src, "_build_system", "build_pymfem.py")
s = open(p).read()
old = "        os.chdir(pwd)\n\n    mfemser = bglb.mfems_prefix\n    mfempar = bglb.mfemp_prefix\n"
new = old + "    if not bglb.build_serial:\n        mfemser = mfempar\n"
if "mfemser = mfempar" not in s:
    assert s.count(old) == 1, "build_pymfem.generate_wrapper changed"
    open(p, "w").write(s.replace(old, new))
print("patched: hypre MIXEDINT + HYPRE_CUDA_SM, swig -DHYPRE_MIXEDINT, nvcc MPI includes, memory.c prefetch for CUDA 13, no serial MFEM")
EOF
[ "${RESUME:-0}" = 1 ] || rm -rf "$SRC/external/hypre/src/cmbuild" "$SRC/external/mfem/cmbuild_par" "$SRC/external/mfem/cmbuild_ser"
export MPICXX=$(command -v mpicxx) MPICC=$(command -v mpicc)
# hypre 2.32's CUDA code derives from thrust::unary_function / binary_function, which CUDA 13 (CCCL 3) removed:
# thrust_compat.h restores them
export CUDAFLAGS="$(mpicxx -showme:incdirs | tr ' ' '\n' | sed 's#^#-I#' | tr '\n' ' ') -allow-unsupported-compiler -include $HOME/hippymfem_nexus/thrust_compat.h"
export NVCC_PREPEND_FLAGS="-allow-unsupported-compiler"
export CUDACXX=$CUDA_HOME/bin/nvcc CUDAHOSTCXX=$(command -v g++)
python -m pip install -q "setuptools>=80.0.1" "numpy>=2" "cmake>=4" "swig==4.3.1"
mkdir -p "$WH"
if ! ls "$WH"/mfem-4.8.0.1-*.whl > /dev/null 2>&1; then
  python -m pip wheel --no-deps --no-build-isolation "$SRC" -w "$WH" \
    -C"with-parallel=Yes" -C"no-serial=Yes" -C"with-cuda=Yes" -C"with-cuda-hypre=Yes" -C"cuda-arch=$ARCH" \
    -C"MPICC=$MPICC" -C"MPICXX=$MPICXX" ${SKIP_EXT:+-C"skip-ext=Yes"}
fi
[ -x "$VENV/bin/python" ] || "$HM_ENV/bin/python" -m venv --system-site-packages "$VENV"
"$VENV/bin/python" -m pip install --no-deps --force-reinstall "$WH"/mfem-4.8.0.1-*.whl
grep -i -E "MIXEDINT|HYPRE_WITH_CUDA|HYPRE_CUDA_SM" "$SRC"/external/hypre/src/cmbuild/CMakeCache.txt | head -5
echo "built: $VENV"
