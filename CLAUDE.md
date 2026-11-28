# CLAUDE.md

Guidance for Claude Code (and other AI assistants) working in this repository.

## What this is

cuda4cpu runs CUDA kernels on the CPU with a plain C++23 compiler. Kernels are
compiled unchanged; CUDA keywords and built-ins are redefined as macros, and the
`<<<grid, block>>>` launch syntax becomes `launch(kernel, grid, block).call(args...)`.
HIP code compiles too, as on HIP's NVIDIA platform: a thin layer of HIP names
over the CUDA implementation. README.md is the overview for users, and
`docs/` the reference.

## Commands

```sh
cmake --workflow --preset debug     # configure + build + test (Debug)
cmake --workflow --preset release   # same, Release
ctest --preset debug -R stencil2d   # run a single test
cmake --preset debug -DCUDA4CPU_ENABLE_VALGRIND=ON   # opt-in options, see CMakeLists.txt
build/release/benchmarks/microbench   # launch, barrier, shuffle and scheduling costs
python3 tests/rewrite/test_rewrite.py tools/cuda4cpu-rewrite   # rewriter unit tests
```

Build trees live in `build/<preset>/` (git-ignored). The presets export
`compile_commands.json` there.

## Layout

- `include/cuda4cpu.hpp`: umbrella header
- `include/cuda_runtime.h`: drop-in for CUDA's header. It includes
  `cuda4cpu.hpp` and does `using namespace cuda4cpu::cuda_api`.
- `include/defines.hpp`: macro overrides for `__global__`, `__shared__`,
  `threadIdx`, `__syncthreads`, and similar. It's included **last** on purpose,
  because these macros would otherwise break the library's own headers.
- `include/launch.hpp`: the public side of the execution engine
  (`launch_conf`, `system`, `thread_block`, `grid_launcher`, `launch()`,
  `dynamic_shared<T>()`). It holds only the launcher template and the inline
  built-in variable getters.
- `include/warp.hpp`: `warpSize`, shuffles, votes, reductions, matches,
  `__activemask` and `__syncwarp`, built on
  `thread_block::warp_shuffle`/`warp_ballot`/`warp_reduce`/`warp_match`/
  `warp_active_mask`/`syncwarp`. Each `__reduce_*_sync` is a warp
  operation of its own kind (`op_reduce_add`..., in the order of
  `thread_block::reduction`), so that lanes at different ones are
  divergent: the lane that releases it reduces the participating lanes'
  values (`fibers::compute_reduction`).
- `include/cooperative_groups.h` (+ `cooperative_groups/reduce.h`, `scan.h`):
  CUDA's cooperative groups, in the global namespace `cooperative_groups` as
  in CUDA, with helpers in `cuda4cpu::detail::cg`. `thread_group` is the
  type-erased base that every group converts to. Tiles of up to 32 threads
  use the warp functions with the tile's lanes as the mask; larger tiles use
  `thread_block::sync_warps`. Block and grid `sync()` keep CUDA's
  signature, so they can't know their caller's line: the divergent barrier
  check names them (`block_sync_name`, `grid_sync_name`, with line 0), and
  can't tell two of them apart. A macro named `sync` would break POSIX's
  `sync()` and every other `sync` member. `coalesced_threads()` is a macro,
  defined at the end of the header, for `cuda4cpu_coalesced_threads`.
- `include/cuda/*.hpp`: the CUDA runtime API (types, errors, device, memory,
  streams, events), plus device-side `atomics.hpp` (on `std::atomic_ref`) and
  `math.hpp`. All CUDA names live in the **inline namespace
  `cuda4cpu::cuda_api`**. `cuda_runtime.h` exports exactly that namespace to
  global scope, so helpers go in `cuda4cpu::detail`, never in `cuda_api`.
  Most functions are header-only. Device properties and aligned allocation
  are in the library.
  The vector types (`float4`, ... in `types.hpp`, `VECTOR_TYPE`) are
  CUDA's structs, at global scope as CUDA's (`CUDA4CPU_VECTOR_STRUCTS`, with
  using-declarations in `cuda_api`), so that argument-dependent lookup
  finds a program's global operators on them from templates in other
  namespaces (`helper_math.h`'s, rocm-examples' `operator<<`; `runtime`
  tests it), except on HIP's AMD platform (`__HIP_PLATFORM_AMD__`
  without `__HIP_PLATFORM_NVIDIA__`, known when `cuda_runtime.h` is
  included, from the drivers' `-D`), where they are aliases of AMD's
  `HIP_vector_type<T, N>` (`hip/amd_vector_types.h`, global scope, HIP 7's
  interface; every operation goes through `operator[]`, so that rocWMMA's
  `HIP_vector_base` specializations, of any storage, work).
- `include/cuda/graphs.hpp` + `lib/graphs.cpp`: CUDA graphs and stream
  capture. The API is declared in the header and defined in the library,
  except what needs a kernel's type: `detail::bound_kernel` (a kernel with
  copies of its arguments, which a kernel node runs), the capture of launches
  and `kernel_address()`, all in `launch.hpp`. Async functions in `memory.hpp`,
  `streams.hpp` and `events.hpp` check `detail::capturing(stream)` and call
  the `detail::capture_*` functions of the library.
- `include/nvtx3/nvToolsExt.h` (and `nvToolsExt.h`): NVTX stand-ins that do
  nothing.
- `include/cuda/small_float.hpp`: the formats smaller than float, as
  `detail::float_format` (exponent and mantissa bits, bias, and how
  infinities and NaNs are encoded: IEEE, E4M3's single NaN, or FNUZ).
  `to_bits<F>` rounds a double to F's bits in any of the four modes, with
  optional saturation, and `from_bits<F>` decodes them exactly. Operations
  are "compute in double, round once", which is correctly rounded for these
  formats, except fused multiply-adds: `fma_bits` rounds the double sum to
  odd first (two-sum gives its error), or a sum on a tie of F after rounding
  to double would round the wrong way. `amd_fp8_bits<F>` is AMD's rounding
  (overflow beyond the largest finite value before rounding), shared by
  `hip_fp8.h` and `amdgcn.h`.
- `include/cuda_fp16.h` and `include/cuda_bf16.h`: `__half`/`__half2` and
  `__nv_bfloat16`/`__nv_bfloat162` and their intrinsics, in `cuda_api`, on
  `small_float.hpp`. Each holds its format's bits. The arithmetic,
  comparison and math functions of bfloat16 are overloads of half's
  (`__hadd`, `hsqrt`, ...). `hip/hip_fp16.h` and `hip/hip_bf16.h` include
  them, the latter with HIP's names (`__hip_bfloat16`, `HIPRT_*_BF16`).
  On HIP's AMD platform, `__half`, `__half2` and their raw structs are at
  global scope, as AMD's (`CUDA4CPU_HALF_GLOBAL`; rocThrust declares
  `struct __half;`), with using-declarations in `cuda_api`, and global
  using-declarations of the operators, which argument-dependent lookup then
  finds (it ignores using-directives). Their operators are function templates
  (`CUDA4CPU_HALF_OPERATOR`, `template <int = 0>`), so that a library's own
  non-template operators win the tie (AMD's are device-only and rocWMMA's
  host-only; cuda4cpu has no such split), and `__half` converts to and from
  `_Float16` exactly.
- `include/cuda_fp8.h` and `include/hip/hip_fp8.h`: 8-bit floats, as
  `small_float.hpp` formats. CUDA's and AMD's rules for what doesn't fit
  differ, and each header follows its vendor's (`detail::nv_fp8_bits`,
  `detail::amd_fp8_bits`): CUDA rounds first and saturates infinities, AMD
  overflows anything beyond the largest finite value and keeps E5M2's
  infinities. HIP has fp8 only on AMD, so `hip_fp8.h` is AMD's API, with
  its FNUZ formats. E8M0 (`detail::e8m0_bits`) is a power of two, shared by
  both. The classes derive from templates (`detail::nv_fp8<I>`,
  `detail::amd_fp8<I, We, Wm>`); CUDA's convert explicitly, AMD's
  implicitly, so `__half(amd_value)` is ambiguous where copy-initialization
  isn't. `hip_fp8.h`'s classes (`__hip_fp8_e4m3`, ...) are at global
  scope, as AMD's, since rocWMMA declares them first.
- `include/cuComplex.h` and `include/hip/hip_complex.h`: complex numbers as
  `float2`/`double2`, with CUDA's formulas (scaled division and absolute
  value, `cuCfmaf`'s order of additions). The HIP names are macros for the
  CUDA ones, except `hipCsqabsf`/`hipCsqabs`.
- `include/curand.h`, `include/curand_kernel.h` and `lib/curand.cpp`:
  cuRAND, at global scope with C linkage as CUDA's. The device API is in the
  header, except the tables in the library (`detail::rand::xorwow_jump`,
  `mrg32k3a_jump`): XORWOW's jumps are 160 x 160 matrices over GF(2) in
  base-16 digits (16 levels of 15 powers, for values and for subsequences of
  2^67), built once. XORWOW's seeding is cuRAND's (constants 0xaad26b49,
  1099087573, ...; public in Apache-2.0 reimplementations), and Philox's
  rounds Random123's, so their integers and uniforms are CUDA's; doubles,
  normals, Poisson values and MRG32k3a's seeding follow rocRAND's methods
  (MIT), not cuRAND's, which aren't public. NVIDIA's own headers are
  proprietary: nothing comes from them. The host API's generators make
  their results from lanes of device-API states, as cuRAND documents its
  orderings: result m from lane `(m / group) % lanes` (XORWOW 4096 lanes of
  1, Philox 65536 of 4, MRG32k3a 81920), each lane a subsequence, so XORWOW's
  and Philox's host results are CUDA's too; lanes keep their states between
  calls, and run in parallel round by round (`in_rounds`: each thread a
  range of lanes, so that a round's results are written together; lane by
  lane, XORWOW took as long on 16 threads as on one), converted as they're
  made (`each_raw`), or, for a pair per result, in place in the output
  (`raw_bytes`). Sobol' points run in chunks per dimension. Sobol'
  direction vectors come from Joe and
  Kuo's direction numbers, packed into `lib/sobol_directions.inc` by
  `lib/make-sobol-directions.py` (BSD: `THIRD_PARTY_NOTICES.md`, installed
  with `LICENSE`); the scrambled sets and constants are cuda4cpu's (a random
  linear scrambling), as cuRAND's own are unknown. `curand.h` and
  `curand_kernel.h` define cuRAND's include guards (`CURAND_H_`), which the
  samples' `helper_cuda.h` tests. `include/hiprand/` is hipRAND on top:
  macros for the C API's names, typedefs, `hiprand()` as a function, the
  const scramble-constant overloads, and the C++ API (`hiprand.hpp`).
  `include/library_types.h` is CUDA's (`libraryPropertyType`,
  `cudaDataType`).
- `include/cublas_api.h`, `cublas_v2.h`, `hipblas/hipblas.h`,
  `rocblas/rocblas.h` (and `rocblas.h`) and `lib/blas.cpp`: cuBLAS, hipBLAS
  and rocBLAS, with C linkage. Their routines take the same arguments in the
  same order, so `lib/make-blas-api.py` generates every API's declarations
  (into the headers' `cuda4cpu-blas: begin ...` blocks) and their functions
  (`lib/blas_api.inc`) from one table (rerun it after editing the table; CI's
  `generated files` job runs `--check`): each converts its arguments
  (`blas::arg` for enumerations, AMD's having the reference CBLAS's values,
  `blas::ptr` to `std::complex`, `blas::scalar_in`) and calls the routine,
  `blas::<core>`, a template on the type, which checks the arguments as the
  BLAS does and runs it through `blas::run`: when called, or as a host node
  (`capture_host`) when the stream is captured. A scalar (`blas::scalar`)
  is its value with the host's pointers, read when called, or the pointer
  with the device's, read when it runs, so a graph's earlier nodes can set
  it (`conjugateGradientCudaGraphs` does). A routine calls a CBLAS
  library's (`cblas_function<F, T, prefix, suffix>`, `cblas_` + prefix + the
  type's letter + suffix, looked up once), which `cblas()` loads with
  `dlopen` the first time: `CUDA4CPU_BLAS` (a library, or `builtin`), or
  OpenBLAS, BLIS, MKL, `libcblas.so.3`, `libblas.so.3`; else cuda4cpu's own
  loops, in parallel (`parallel_for`: outside parallel regions, with enough
  work). The handle's context is shared by every API; statuses are mapped
  per API (`api_status`). Management, copies and the mixed-precision
  products (`cublasGemmEx`, `Hgemm`: operands converted to the computation's
  type, `gemm_ex`) are written by hand.
- `include/cufft.h`, `cufftXt.h`, `hipfft/hipfft.h`, `hipfft/hipfftXt.h`,
  `rocfft/rocfft.h` and `lib/fft.cpp`: cuFFT, hipFFT and rocFFT, with C
  linkage, on pocketfft (`lib/third_party/pocketfft`, BSD-3-Clause, pinned
  by commit in its README and `THIRD_PARTY_NOTICES.md`, with one change:
  `POCKETFFT_OPENMP` runs `thread_map`'s shares on the OpenMP threads; its
  own pool competed with OpenMP's spinning threads, and a transform right
  after a kernel took 3 to 7 times as long). Every API's plan is
  an `fft::plan`: kind, precision, lengths (slowest first; rocFFT's are
  fastest first and reversed), batch, and the input's and output's layouts
  (strides per dimension, distance, offset, in elements of each array).
  cuFFT's basic layout is decided when the transform runs
  (`basic_layouts`), since a real array is padded in place. `execute_typed`
  runs a batch through pocketfft with byte strides and the batch as an
  extra dimension that isn't transformed; callbacks load the input into a
  copy, or store the output from one, element by element with the
  program's offsets. cuFFT's handles are ints (an index into `handles`),
  hipFFT's and rocFFT's pointers. `lib/stream_tasks.hpp` (`run_on_stream`)
  is the BLAS's and FFT's way of running work in a stream's order: now, or
  as a host node that the graph owns (`capture_host_owned`).
- `include/mma.h`: CUDA's warp matrix functions (`nvcuda::wmma`), for half,
  bfloat16, tf32, double and 8-bit integers. Lane l holds elements
  `l * num_elements ...` of the tile, modulo its size, in the order of the
  fragment's layout (row-major for accumulators), so loads are contiguous;
  half's A and B have CUDA's 16 elements per lane, so lanes hold copies.
  `load_matrix_sync`, `store_matrix_sync` and `mma_sync` sync the warp, as
  PTX's `.sync` does, and `store_matrix_sync` again after its stores (a
  GPU's are one instruction). `mma_sync` converts A and B into a thread-local buffer
  per warp (the block's, like `__shared__`), syncs, and each lane computes
  its row of D: exact products, float sums in order of k (`fma` only for
  double: without `-mfma` it's a libm call, and float products of these
  types are exact). Syncs are about half of its time; a warp operation that
  the releasing lane computes would need one.
- `include/cuda/texture.hpp`: texture objects (CUDA's descriptors,
  `cudaCreateTextureObject`, ..., and `tex1Dfetch`), of linear and pitched
  memory only: a handle points to a copy of the descriptors. CUDA arrays and
  their textures aren't implemented. rocPRIM's texture cache iterator, which
  rocThrust includes, needs the types and functions.
- `include/thrust/`: cuda4cpu's overlay of NVIDIA's Thrust (CCCL), before it
  on the include path, for its OpenMP backend, which `cuda/cccl.hpp`
  selects (`THRUST_DEVICE_SYSTEM`, with `CCCL_DISABLE_NVTX` and
  `CCCL_DISABLE_FP16_SUPPORT`: CCCL declares `struct __half;` and the other
  extended types at global scope, which collide with cuda4cpu's in
  `cuda_api`). `cuda_runtime.h` includes it, and so does the overlay's
  `detail/config.h`, which every Thrust header includes first, for sources
  that include Thrust before `cuda_runtime.h` (CCCL 2.8 then took its CUDA
  backend). `system/omp/memory_resource.h` replaces CCCL's with
  `cudaMalloc`/`cudaMallocManaged` resources, and
  `system/omp/detail/malloc_and_free.h` adds OpenMP overloads of `malloc`
  and `free` on `cudaMalloc`, so that Thrust's memory is device memory to
  cuda4cpu; `system/omp/detail/execution_policy.h` brings
  `thrust::system_error` along, as CUDA's backend does;
  `system/cuda/detail/cuda4cpu.h` is the CUDA system's names on OpenMP's
  (`thrust::cuda::par` with `.on(stream)`, `vector`, `cuda_category`, ...),
  which `system/cuda/*.h`, `device_vector.h` and `execution_policy.h`
  include. `thrust::cuda`, `cuda_cub` and `system::cuda` are aliases of
  `cuda4cpu_cuda_system`, so every top-level `system/cuda/` header of CCCL
  needs an overlay: CCCL's would reopen them as namespaces. CCCL 2's
  `future.h` needs the CUDA backend: its overlay is an `#error`. Every overlay passes through to the next header with rocThrust
  (`ROCTHRUST_VERSION`) or another device system. `cuda/std/type_traits`
  and `cuda/cmath` defer to CCCL's (`__has_include_next`).
  `include/hip/amd_detail/host_defines.h` stands in for AMD's, and
  `defines.hpp` defines its guard, which rocThrust tests.
- `include/cuda/async_copy.hpp` (`cuda/pipeline`, `cuda/barrier`) and
  `include/cooperative_groups/memcpy_async.h`: libcu++'s asynchronous
  copies and cooperative groups'. A copy is done when `memcpy_async`
  returns (a group's: its first thread copies it all, `detail::group_copy`,
  since a tile of a partial warp has fewer threads than its size),
  so pipelines of a thread do nothing, and `cg::wait` syncs the group.
  `cuda::barrier` counts arrivals in atomics and waits with
  `thread_block::interleave()`, so the block's other threads run. A
  pipeline that a group shares (`pipeline<thread_scope_block>`) has a
  `detail::stage_barrier` pair per stage in `pipeline_shared_state`:
  producers arrive at `produced_` when they commit and wait at `consumed_`
  for the stage's last use to end; consumers the other way round. Each
  thread counts its own commits and releases (`head_`, `tail_`), so `quit()`
  (and the destructor) leaves each stage without arriving twice in one
  phase; a second `quit()`, or one on a moved-from pipeline, does nothing.
  `make_pipeline` (`detail::pipeline_maker`) syncs the group three times to
  count producers and consumers, or once with a count of producers (as
  libcu++'s, any threads: a thread's role is that of the calls it makes).
  Only block scope: the stage barriers rely on the block's threads taking
  turns on one OS thread. `cuda/cmath` (`ceil_div`, `round_up`,
  `round_down`) and `cuda/std/type_traits` (`cuda::std`, a using-directive
  of `::std`) are libcu++'s too; code in namespace `cuda` writes `::std::`.
- `include/hip/`: HIP, on top of the CUDA API.
  - `hip_runtime_api.h`: HIP's runtime API. Every HIP name that is a CUDA
    name with another prefix is a `#define` for it (`hipMalloc` →
    `cudaMalloc`), listed by the CUDA header that defines it. Add the HIP
    macro when you add a CUDA function, type or constant that HIP has.
    `hipError_t` is `cudaError_t`: HIP's codes have CUDA's values.
  - What HIP does differently lives in the inline namespace
    `cuda4cpu::hip_api`, which the header exports like `cuda_api`:
    `hipDeviceProp_t` (derived from `cudaDeviceProp`),
    `hipDeviceAttribute_t`, `hipGetErrorName`, `hipHostMalloc`,
    `hipPointerAttribute_t`, HIP's driver-API copies and memsets, virtual
    memory management (`hipMem*`, on the library's `detail::vmm_*`) and
    contexts (`hipCtx*`, a per-OS-thread stack of `ihipCtx_t`, with the
    primary context current when it's empty). Helpers go in
    `cuda4cpu::detail`: a `detail` namespace inside `hip_api` would hide it,
    and any other namespace in it would reach global scope.
  - `hip_ext.h`: AMD's launches between events, `hipExtLaunchKernelGGL` (a
    macro, or a function template like `hipLaunchKernelGGL`) and
    `hipExtLaunchKernel`.
  - `hip_runtime.h` adds the kernel language: the mask-less warp functions,
    `hipLaunchKernelGGL` (a macro, or a function template with
    `HIP_TEMPLATE_KERNEL_LAUNCH`), `HIP_DYNAMIC_SHARED`, `hipThreadIdx_x`
    and the like, and the `__HIP_ARCH_HAS_*` macros. On the AMD platform,
    also what AMD's headers have and libraries use: `HIP_vector_type`
    (`detail::hip_vector`, to CUDA's vector types), `__hip_assert`, and the
    atomics' `unsigned long` overloads, in `hip_api` (at global scope they
    would hide CUDA's from `::atomicAdd`), which call `cuda_api::`'s
    explicitly. `hip_bfloat16.h` (AMD's `hip_bfloat16` class) and
    `device_functions.h` too, on both platforms.
  - `hip_common.h` defines `__HIP_PLATFORM_NVIDIA__`, and `__HIPCC__` with
    `__CUDACC__`. With `__HIP_PLATFORM_AMD__` (the drivers'
    `--cuda4cpu-platform=amd` or `CUDA4CPU_HIP_PLATFORM=amd`, which pass all
    the macros; `hip_platform` in the driver), HIP's AMD platform instead:
    an RDNA3 or RDNA4 GPU, `gfx1100` unless a `__gfx11xx__` or
    `__gfx120x__` macro names another (`--offload-arch`), with `__AMDGCN__`,
    `__GFX11__` or `__GFX12__`,
    `__AMDGCN_WAVEFRONT_SIZE__` 32 and `CUDA4CPU_AMDGPU_TARGET`, which
    `hipGetDeviceProperties` reports as `gcnArchName` (and `major`/`minor`),
    and `__amdgcn_processor__`: rocPRIM 7.2's `trampoline_kernel` runs its
    body only for the architecture that names, and without it a device
    algorithm silently did nothing.
    `__HIP_DEVICE_COMPILE__` stays undefined, like `__CUDA_ARCH__`. The
    rewriter's HIP prologue defines `__HIP_PLATFORM_NVIDIA__` only without
    it.
  - `amdgcn.h` (included by `hip_runtime.h` on the AMD platform): AMD's
    `__builtin_amdgcn_*`, phase 1 of the roadmap's plan, as inline functions
    at global scope (code calls them as `::__builtin_amdgcn_...`; both GCC
    and Clang accept the names). Lane operations are macros, like
    `__activemask()`, for `cuda4cpu_amdgcn_<name>` functions that take the
    call's place first, and go through `detail::amdgcn::exchange`: EXEC is
    the lanes that reach that call together (`warp_active_mask`, so lanes
    in two branches don't merge), each lane writes its value to a
    thread-local slot of its warp, a `__syncwarp(exec)` waits for the
    others, every lane copies all the slots, and a second one keeps them
    from being overwritten too early. The builtins' names are functions too,
    for calls around the macros, which share one place. DPP (`dpp_source`), `ds_swizzle` and `permlane` compute each
    lane's source from LLVM's encodings (`SIDefines.h`), and
    `ds_swizzle`'s FFT and rotate modes from rocjitsu's `ds_swizzle.cpp`
    (checked against an RDNA4 GPU). `s_barrier` is a
    `__syncthreads()` named `s_barrier_name` for the divergent barrier
    check, and `s_sleep` calls `thread_block::interleave()`, so that
    spin-waits progress. Builtins with `ext_vector_type` operands will need
    Clang (the user's decision), and go under `__clang__`. The
    non-template builtins are `extern "C"`, because rocPRIM declares
    `extern "C" void __builtin_amdgcn_s_sleep(int);`. The `__hip_atomic_*`
    functions (`__HIP_MEMORY_SCOPE_*`) are defined only when
    `!__has_builtin(__hip_atomic_load)`: Clang has them as builtins.
    Phase 2 added RDNA4's builtins: the split barrier, and the OCP fp8/bf8
    conversions (`fp8_stochastic` is rocBLAS's algorithm, which AMD's
    `hip_fp8.h` uses where the GPU has no instruction), and buffer
    resources: `__amdgpu_buffer_rsrc_t` is a struct of the descriptor's 4
    dwords, as `make_buffer_rsrc` lays them out in LLVM, and
    `buffer_address` applies the out-of-range rules of AMD's rocjitsu
    (`addr_calc_buffer.h` in ROCm/rocm-systems, qualified on gfx1100 and
    gfx1201): no ISA manual could be fetched.
  - `amdgcn_wmma.h` (included by `amdgcn.h` with Clang): the WMMA and
    SWMMAC builtins of 32-lane wavefronts, phase 3. They're lane
    operations: `mm::run` writes each lane's A, B and index to a
    per-warp thread-local slot (`mm::operands`), `__syncwarp(exec)`, and
    each lane computes its 8 elements of D from every lane's (`warp_call`),
    then syncs again. The layouts are AMD's Matrix Instruction Calculator's
    (`InstCalcGfx11`, `InstCalcGfx12` in `matrix_calculator.py`) and
    rocjitsu's (`lib/arith/src/wmma`), which disagree only on the 4-bit
    SWMMAC with K = 64 (rocjitsu's is used). The arithmetic is rocjitsu's
    "loose" model: block order and rounding of 16-bit results, integer
    stages with clamp; its bit-exact model of the hardware's dot units
    isn't reproduced. The `cuda4cpu_amdgcn_*` functions the macros call
    are templates that bit-cast any operand of the right size
    (`lax_operand`) and return a `lax_result`, which converts to any vector
    of its size, as Clang's builtins do: rocWMMA passes 8 halves as 4
    floats and assigns the result with `= {...}`. CDNA's MFMA/SMFMAC names
    (from Clang's reference) are variadic templates that abort, so that
    rocWMMA's gfx9 branches, whose calls aren't dependent, compile.
- `lib/cuda4cpu.cpp`: the main compiled source. It holds all the fiber code
  (guarded stacks, the x86-64 assembly context switch and its
  `ucontext`/`_setjmp` fallback, the barrier scheduler, the per-OS-thread
  fiber cache), the crash reports (`detail::crash_report`, see Gotchas) and
  `system` (topology via OpenMP plus optional libnuma).
- `lib/memory.cpp`: the registry of allocations (for pointer attributes,
  `cudaFree`, `cudaMemcpyKind` direction checks and the leak report), the
  unified memory hints that `cudaMemRangeGetAttribute` returns, and HIP's
  virtual memory management (see Gotchas).
- `tools/cuda4cpu-gdb.py`: gdb convenience functions (`$threadIdx()`, ...)
  and the `cuda4cpu` command (`cuda4cpu`, `cuda4cpu threads`,
  `cuda4cpu thread`), which read `thread_block::Vars_` and
  `thread_block::Current_`. The library is always built with `-g` so that gdb
  knows those variables' types. `cuda4cpu thread` never writes to the
  program: a Python unwinder makes the suspended fiber's frames (from its
  saved context, a stack pointer or a `jmp_buf` mangled with glibc's pointer
  guard) the callers of the frame the OS thread stopped in, and a frame filter
  hides that frame. Resuming in any way, MI included, drops the selection.
- `tools/cuda4cpu-rewrite`: rewrites `kernel<<<...>>>(...)` and
  `extern __shared__ T x[];` in a `.cu` file and in the local headers it
  includes. It also:
  - drops a `(void *)` cast on the kernel passed to
    `cudaLaunchKernel`/`cudaLaunchCooperativeKernel`
  - turns `(void *)kernel` elsewhere into `cuda4cpu::kernel_address(kernel)`,
    for the `__global__` functions it has seen (`find_kernels`)
  - turns `.gridDim`/`->gridDim` (and `blockDim`) into `cuda4cpu_gridDim`,
    the name of the `cudaKernelNodeParams` fields, and so the variables,
    parameters and fields the program declares with those names, where the
    declaration is in scope (`find_dim_variables`), as the tensor-core
    samples' `dim3 gridDim;` in host code: after a type (`dim3`, `&`, `*`,
    `std::vector<dim3>`), or a later declarator of a statement that starts
    with a type; a parameter's scope is the function's body, past a
    constructor's initializers, or a for/if/while/switch statement. Not
    variables of member functions defined out of line. Also `C::gridDim`,
    qualified by a class (rocWMMA's `fragment<...>::blockDim()` defined
    out of line), not `::gridDim`.
  - turns `extern __shared__ T x[][N]` into a pointer to arrays,
    `dynamic_shared<T[N]>()`
  - turns `clock()` inside `__global__`/`__device__` bodies into
    `cuda4cpu::device_clock()`
  - inserts `cuda4cpu::loop_tick();` after the `{` of the outermost loops of
    `__global__`/`__device__` bodies (`find_loop_bodies`). Inner loops and
    bodies that aren't blocks are left alone, so that inner loops still
    vectorize.
  - rewrites `HIP_DYNAMIC_SHARED(T, name)` like `extern __shared__ T name[];`,
    and drops the cast in `hipLaunchKernel`/`hipLaunchCooperativeKernel`

  The rewritten `.cu` file starts by defining `__CUDACC__`, `__NVCC__` and
  nvcc's version (`NVCC_MACROS`, 12.0.140), as nvcc's host pass sees them:
  CCCL checks that the compiler's version matches `CUDART_VERSION`, and
  takes its host paths only for nvcc. `--language hip` (the default for
  `.hip` files) also defines `__HIPCC__` and `__HIP_PLATFORM_NVIDIA__`; on
  HIP's AMD platform (`__HIP_PLATFORM_AMD__` from the driver), `__HIP__` and
  not `__CUDACC__` or `__NVCC__`, as AMD's hipcc: rocThrust picks its HIP
  backend by them. It uses Python 3, standard library only.
  The drivers pass it the compile's include directories (`include_dirs`:
  `-I`, `-iquote`, `-isystem`, without cuda4cpu's and `/usr/include`), and
  it follows `#include <...>` (and quote includes not found next to the
  file) into them: such a library header is shadowed only if it or a header
  it includes changes (`rewrite` returns whether it did; `done` holds the
  copy, or None). Else its include stays as written, except a quote include
  next to the including header, which a shadowed copy points to the original
  path (`redirects`, applied after `changed` is computed, or every header
  above it would be shadowed too). rocPRIM's device algorithms launch kernels
  in headers. The driver puts each include directory's shadow mirror
  (`<shadow dir><abs dir>`) on the include path right before it, with the
  same option (`with_shadow_mirrors`), so that lookups
  the rewriter couldn't follow (`#include MACRO`, rocThrust's) find the
  shadow copy too: finding both defined a header twice. NVIDIA's CCCL
  (`is_cccl`: `thrust/version.h`, `cub/version.cuh` or `cuda/std/version`,
  but not rocThrust's `thrust/rocthrust_version.hpp`) isn't passed to the
  rewriter: on Thrust's OpenMP backend it launches nothing, and the rewriter
  would shadow most of it (loop_tick in its `__host__ __device__` loops).
  `-isystem` directories go to the rewriter as `--system-include-dir`: the
  copies of headers found through them, or next to such a header
  (`Rewriter.system`), start with `#pragma GCC system_header` (before the
  `#line`), since the copy is included by its path, and a library's
  warnings would otherwise fail `-Werror`. A `-I` of an `-isystem`
  directory is ignored, as GCC does. `without_trailing_x_none` drops the
  `-x none` options after the last input, which Clang's `-Werror` rejects.
  `tools/cuda4cpu-c++.in`: the compiler driver, configured into
  `build/<preset>/tools/cuda4cpu-c++` (absolute build-tree paths) and, for
  installation, with paths relative to its own directory. The same template
  also becomes `cuda4cpu-hipcc` (`CUDA4CPU_DRIVER_MODE` is `hip`), which
  compiles every C++ source as HIP and drops hipcc's options for AMD GPUs,
  and `cuda4cpu-nvcc` (`nvcc`), which takes nvcc's command line:
  `translate_nvcc` turns it into the host compiler's, from `NVCC_OPTIONS`
  (each nvcc option's names, spelled with one dash or two, with `=value` or
  the next argument), and handles nvcc's own steps (`--version`, `-v`,
  `--dryrun`, `-dlink`, `-lib`, `-cuda`). It defines `__NVCC__` and
  `__CUDACC_VER_*__` (12.0.140, as `CUDART_VERSION`). Every driver raises
  an older `-std` to C++23 (`raise_standard`): cuda4cpu's headers don't
  compile with less. CMake identifies `cuda4cpu-nvcc` as NVIDIA's nvcc from
  `--version`, from `-v`'s `#$ NAME=value` lines (`nvcc_environment`: the
  toolkit's root, include and library directories, and an `-arch
  compute_52` for the default architecture) and from the link command `-v`
  shows, which must contain `LIBRARIES`' `"-L..."` and whose first word CMake
  links CUDA programs with: nvcc mode links through `cuda4cpu-c++`
  (`HOST_DRIVER`), with the toolkit's `-lcudart_static`. A driver creates
  its work directory only when it rewrites a source, or that link would
  delete the sources nvcc mode rewrote. `--options-file` reads CMake's
  response files. CMake before 4.1 accepts only NVIDIA's exact banner (`nvcc:
  NVIDIA (R) Cuda compiler driver`), which cuda4cpu-nvcc doesn't print, so
  the CMake languages need 4.1 or later. CI's setup action installs
  Kitware's CMake 4.2.3, cached, for that.
  Both handle `.hip` files and `-x cu`/`-x hip`. The rewritten sources go in
  `<output>.cuda4cpu-src/` (a temporary directory without `-o`, or when the
  output isn't a file, as `/dev/null`, or its directory can't be written), removed
  after the compile: their paths reach the command line and the
  preprocessed output, so they must be the same on every build for ccache to
  hit. So the dependencies the compiler writes (`-MD`, `-MF`, `-M`, ...)
  name deleted files, and Ninja and Make rebuilt every object every time:
  `compile_sources` restores the original paths in them
  (`restore_dependencies`, a shadow header's being its path under the
  shadow directory). Without `$CUDA4CPU_CXX` or `$CXX`, the driver runs the
  compiler that built the library (`CUDA4CPU_DRIVER_CXX`): it used to run
  `c++`, and a Clang-built library then had GCC's libgomp in the same
  process as its libomp. A `$CXX` that is a cuda4cpu driver is skipped, or the driver would
  run itself, and any other such loop stops at once: the driver sets
  `CUDA4CPU_DRIVER_RUNNING` for the compiler, and fails if it starts with it.
  (A driver running itself until the timeout used up the machine's memory.)
- `cmake/cuda4cpu-toolkit.cmake`: a directory laid out like a CUDA toolkit
  (`build/<preset>/toolkit`, installed as `<libdir>/cuda4cpu/toolkit`), for
  build systems written for nvcc: `bin/nvcc` links to `cuda4cpu-nvcc`,
  `include` to the headers, and `lib64` has `libcudart.so`,
  `libcudart_static.a`, `libcuda.so`, `libcurand.so`,
  `libcurand_static.a`, `libcublas.so`, `libcublasLt.so`, `libcufft.so`
  and their static archives as linker scripts (`INPUT(-lcuda4cpu <OpenMP>)`, so
  they resolve through `-L` wherever it's installed, for libraries named
  by path, as CMake's `CUDA::curand`; every driver drops `-l` of the
  libraries libcuda4cpu provides, `PROVIDED_LIBRARIES` (`cudart`, `curand`,
  `cublas`, `cufft`, `amdhip64`, `hiprand`, `hipblas`, `rocblas`, `hipfft`,
  `rocfft`, ...), so that a real one a `-L` finds isn't linked,
  and links with `-L` the toolkit's `lib64` and `lib` before libcuda4cpu's
  directory), next to links to libcuda4cpu and its soname, and an empty
  `libcudadevrt.a`. `nvvm/libdevice` is empty: CMake checks it exists.
  `bin/cuda4cpu-c++` and `cuda4cpu.cmake` (from
  `cmake/cuda4cpu-toolchain.cmake`) are a toolchain file for projects with
  `LANGUAGES CUDA` or `HIP`: nvcc for CUDA and HIP (`CMAKE_HIP_PLATFORM`
  nvidia, with the toolkit as `CMAKE_HIP_COMPILER_ROCM_ROOT`), and
  `cuda4cpu-c++` for C++, so that host `.cpp` files that include CUDA's
  headers get C++23 and OpenMP, and programs an rpath. It's laid out like a
  ROCm installation too: `bin/hipcc`, `bin/hipconfig`, and `lib` with
  `libamdhip64.so` (a linker script), links to libcuda4cpu, and HIP's CMake
  package (`lib/cmake/hip`, from `cmake/hip-config.cmake`: `hip::host`,
  `hip::device`). The toolchain file sets `hip-lang_VERSION`, which
  projects test and CMake sets only on AMD.
- `tools/cuda4cpu-hipconfig.in`: HIP's `hipconfig`, for HIP's NVIDIA
  platform (`--platform` nvidia, `--compiler` nvcc), with the toolkit as
  HIP's and ROCm's path. Values print without a newline unless `-n`, as
  hipconfig's. `cuda4cpu-hipcc` also answers `--version`, reads
  `HIPCC_COMPILE_FLAGS_APPEND`, `HIPCC_LINK_FLAGS_APPEND` and
  `HIPCC_VERBOSE` (`hipcc-cmd:` lines), and `--emit-static-lib` compiles
  the sources (calling `main` for each) and archives them.
- `tools/cuda4cpu-mcp.in`: an MCP server (stdio, JSON-RPC one message per
  line, standard library only) with `compile`, `run`, `check`,
  `test_kernel` and `capabilities` tools, on cuda4cpu-nvcc and
  cuda4cpu-hipcc next to it. Each tool has a `title`, `annotations` (only
  `compile` and `capabilities` are read-only: the others run the program
  unsandboxed, so they're destructive and open-world) and an `outputSchema`
  (`COMPILE_OUTPUT`, `RUN_OUTPUT`, `CHECK_OUTPUT`) that its
  `structuredContent` must match; the descriptions say when to use each
  tool rather than the others, what it does to the system and what it
  costs, as Glama's tool definition score asks. Keep them in sync with the
  results. A client that negotiates an older protocol gets only its
  version's fields (`tool_definition`: annotations from 2025-03-26, title,
  `outputSchema` and `structuredContent` from 2025-06-18).
  `check` runs a sanitizer build first (memory errors stop it, since other
  results would be unreliable and a corrupted heap can hang), then the
  default order twice (exit code, and whether the output is deterministic),
  once with `CUDA4CPU_INIT_MEMORY=0xff` (`reads uninitialized memory` if
  the result changes), then the other `CUDA4CPU_SCHEDULE` orders, comparing
  with the default one. Every run has `CUDA4CPU_LEAK_CHECK=warn`, so the
  harness of `test_kernel` frees its arrays. Findings come from cuda4cpu's `cuda4cpu: warning:` reports (warn
  mode), AddressSanitizer's and UBSan's reports (`user_frame` picks the
  first frame in the program's directories), time-outs and crashes. Keep its
  patterns in sync with the reports' wording in `lib/`. `test_kernel`
  generates a program (`HARNESS`, filled in by `harness_of`) that launches
  one kernel with arguments given as values or generators, compares its
  outputs with expected values or a `reference` function, and prints
  `CUDA4CPU_TEST` JSON lines, which `test_results` reads; it then goes
  through `check_program`. The harness's placeholders are `__CUDA4CPU_X__`:
  `@X@` would be replaced by `configure_file`. `capabilities` reads
  `features.md` and `limitations.md` from the docs, which are installed to
  `<datadir>/doc/cuda4cpu` for it.
  The same template is configured as `cuda4cpu-check` (`TOOL` is `check`,
  from `CUDA4CPU_TOOL`): `check_main` is `check`'s command line, on sources
  (`Program`) or a program built already (`Prebuilt`, which warns if the
  file doesn't name cuda4cpu; built with the sanitizers, which it finds by
  their symbols, it is its own sanitizer build, and every run gets their
  environment, `run_environment`), printing
  `summary_lines`, the JSON result, or GitHub annotations and a job summary
  (`--format github`, which the action's `check` input uses). It exits with
  0, 1 when it finds something, or 2 when the program can't be checked.
- `cmake/cuda4cpu-cuda.cmake`: `cuda4cpu_add_cuda_sources()` and
  `cuda4cpu_add_hip_sources()` (any extension), used in-tree and installed
  with the package config. It finds the rewriter through the
  `CUDA4CPU_REWRITE` global property.
- `compat/`: the compatibility suite. `suites.json` lists programs from
  cuda-samples, Rodinia and rocm-examples (HIP), pinned by revision, with
  their sources, include directories, arguments and checks: `expect` and
  `reject` are output regexes, `verified: false` marks programs that don't
  check their results, `skip` gives a reason not to run one, `timeout`
  gives a long program more time (such programs start first), and `env`
  sets environment variables (the tensor-core samples' compute capability).
  A suite's `dependencies` are other repositories, pinned by revision,
  fetched into `<work>/src/dependencies/<name>` and configured
  (`configure`: files generated from `.in` templates' `@VAR@`s), which
  programs name in `requires` and as `{name}` in include directories.
  `"compiler": "clang"` marks a program that only Clang compiles (rocPRIM's):
  with another host compiler (from the driver's `--version`), it's skipped
  as unavailable, which keeps its baseline status. CI's
  `compatibility-clang` job builds cuda4cpu with Clang 18 and runs them
  (`--filter '*/roc[ptw]*_*' --filter '*/hipcub_*'`: rocPRIM's, rocThrust's,
  hipCUB's and rocWMMA's; `--filter` repeats). cuda-samples' Thrust programs
  take NVIDIA's CCCL as a dependency. `run.py`
  fetches the suites, builds each program with `cuda4cpu-c++`, or
  `cuda4cpu-hipcc` for suites with `"driver": "hipcc"` (`.c` files with the
  C compiler), runs it, and reports. `baseline.json` holds the expected status of each
  program: CI fails if a passing program regresses. When a change makes
  programs pass, update the baseline in the same PR with `--update-baseline`
  (with `--filter`, the other programs keep their status).
  Run it locally with
  `compat/run.py --driver build/release/tools/cuda4cpu-c++ --work /tmp/compat --filter 'rodinia/*'`.
  `compat/upstream-bugs/` holds fixes, not reported upstream, for bugs that
  cuda4cpu-mcp's `check` (or a comparison with the host's results) found in
  the suite's programs, against the pinned revisions. The suite runs the
  programs unpatched.
- `docs/`: the user documentation that the README links to: `usage.md`
  (building, using it in a project, what the rewriter does), `features.md`,
  `hip.md`, `compatibility.md`, `how-it-works.md`, `debugging.md` and
  `limitations.md`. `docs/images/` has the social preview, and the logos that
  `make-logo.py` generates: the square `logo.svg`/`logo.png` and the README's
  `wordmark.svg` (by absolute URL, for sites that copy the README), in Ubuntu
  Bold as outlines on a transparent background, in colors readable on light
  and dark pages alike. Nothing switches colors: an SVG shown as an image
  sees the OS's color scheme, not the page's, and so does GitHub's new
  repository view for a `<picture>` when its themed-picture script doesn't
  load; the `#gh-dark-mode-only` links are deprecated. When the compatibility suite's results change, update the
  table in `docs/compatibility.md`, the count in the README's badge and
  bullets, and `ROADMAP.md`. `ROADMAP.md` lists planned features and
  performance work; `CONTRIBUTING.md` is for contributors.
- `examples/`: `cmake-project` (cuda4cpu through `FetchContent`) and `bugs/`
  (a missing `__syncthreads()` and an out-of-bounds kernel), which the
  README shows. CI's `examples` job builds the project against the checkout
  (`FETCHCONTENT_SOURCE_DIR_CUDA4CPU`) and checks that the bugs are exposed,
  including the line AddressSanitizer reports in `out_of_bounds.cu`.
  The project and the README's `FetchContent` snippet pin the latest release
  (`GIT_TAG`), and so do the action's `@v...` in the README, `docs/usage.md`
  and `docs/debugging.md`, and `action.yml`'s examples. Before tagging a new
  one, `packaging/set-version.py X.Y.Z` writes it there, in the top-level
  `CMakeLists.txt`'s `VERSION`, `server.json`'s `version` and image tag, and
  `glama/Dockerfile`'s image tag (its `PLACES`: add a place there when a file
  starts naming the release). The `Packages` workflow runs `--check` on every
  pull request, and fails a release whose tag doesn't match.
- Packages (`.github/workflows/release.yml`, the `Packages` workflow): the
  release archive (`cuda4cpu-linux-x86_64.tar.gz`, with a versioned top
  directory, so that `releases/latest/download/` finds it; built with GCC 14
  and without libnuma; the install is relocatable), the Docker image
  (`Dockerfile`: `ghcr.io/javier-cabezas/cuda4cpu`, cuda4cpu in
  `/usr/local` with GCC 14, CMake and OpenBLAS, the MCP server by default, labeled
  with its MCP Registry name) and the MCP Registry entry (`server.json`,
  published with `mcp-publisher` through GitHub's OIDC). `glama.json` and
  `glama/Dockerfile` (the released image) are for Glama's directory, which
  builds a server from them and lists it as deployable once it starts and
  answers introspection; Glama's schema defines only `maintainers`, the
  other fields follow listed servers. `action.yml` at the
  root makes the repository an action that installs an archive.
  `packaging/smoke-test.sh <prefix>` checks an installation: the drivers,
  the CMake package, the toolchain file (CMake 4.1+), the MCP server's
  `check` and `test_kernel`, and `cuda4cpu-check`. The action's `check`
  input runs `cuda4cpu-check --format github` with the input's words. Pull requests build the archive, install it with
  the action and test it, and build and test the image; a published release
  uploads the archive, pushes the image and publishes `server.json`.
- `benchmarks/microbench.cpp`: micro-benchmarks. Use them to back any
  performance claim, and compare medians: run-to-run noise is large.
- `tests/`: each test returns non-zero on failure.
  - `interleave_{auto,off,1,3}` (`interleave.cu`, through the rewriter):
    loops with barriers, shuffles and early exits give the same results with
    any interleaving, and a thread that spins on another thread of its block
    finishes when they take turns
  - `barriers`: early exits and divergent-block barrier semantics, 3D
    blocks that reach a barrier or a shuffle in the middle of direct mode,
    and rounds of barriers with shuffles and early returns in blocks of 1 to
    1024 threads
  - `launch`: thread and block numbering, and fiber cache reuse and eviction
  - `stacks`: deep stacks, `cudaLimitStackSize`, the guard page (forks a
    child that must die with `SIGSEGV`), and a 32 KB parameter by value,
    which overflowed 64 KB stacks in Clang's Debug build and under
    AddressSanitizer (`detail::thread_stack_size` adds room for large
    arguments)
  - `crash` (`crash.cu`, `crash_test.cmake`): kernels that crash (invalid
    accesses in direct and fiber mode, a stack overflow, a division by
    zero, an `abort()` launched with `cudaLaunchKernel`, a program
    with its own `SIGSEGV` handler), each reported once with its CUDA
    thread, block and launch line, and a crash in host code, not reported.
    It passes under AddressSanitizer and UBSan too.
  - `device_assert` (and `device_assert_random`, in random order):
    a failed `assert()` in a kernel prints CUDA's message for each failing
    thread, the others go on (between barriers too), `cudaErrorAssert` is
    sticky (synchronizing calls, queries, copies, memsets, launches that
    don't run) until `cudaDeviceReset()`, later blocks of a grid don't run
    (on one OS thread), a graph stops at the kernel that fails and doesn't
    run again, a message longer than 1 KB keeps its end, and a host
    `assert` still aborts (in a forked child). It `#undef`s `NDEBUG`, and
    matches the function name whichever way the compiler spells it.
  - `memory_checks` (`memory_checks.cu`, `memory_checks_test.cmake`):
    `CUDA4CPU_INIT_MEMORY` fills every kind of allocation (graph allocations
    on each launch), and `CUDA4CPU_LEAK_CHECK=warn` reports exactly the
    leaks (device, managed, pinned, HIP's pinned and graph memory), by line
    (it's built with `-g`), largest first, by function in a copy built
    without `-g`, and by offset without a symbolizer, with `llvm-symbolizer`
    alone (under a versioned name) and `addr2line` alone, and not memory
    that a static destructor or a destructor function frees
  - `warp`: every shuffle and vote variant (widths, partial warps), every
    `__reduce_*_sync` (all lanes, and the odd lanes alone, in full and
    partial warps), exited lanes, and lanes that branch to
    `__syncthreads()` (once, and in a loop)
  - `atomics`: every atomic function, racing across blocks (16-bit
    `atomicCAS` on neighbors in one word)
  - `graphs` (`graphs.cu`, through the rewriter): stream capture with fork
    and join, explicit graphs with every node type, `cudaGraphExecUpdate`,
    conditional nodes, graph memory (reallocated at the same address after
    `cudaFree`), 2D/3D copies and the device clock
  - `cooperative_groups`: every group type and operation, including partial
    warps and tiles, tiles of several warps that sync independently, or
    while some of their threads are at `__syncthreads()` or return,
    `coalesced_threads()` in a branch (warp-aggregated atomics), and
    `grid.sync()` across rounds of a cooperative launch, and the forms of the
    calls that are macros (using-declarations of `coalesced_threads`, calls
    around the macros, qualified `::coalesced_threads()`,
    `cuda4cpu::__activemask()` and `::cudaLaunchKernel`)
  - `runtime`: error codes and the last error, launch limits, allocation,
    texture objects of linear memory (`tex1Dfetch`, normalized reads),
    copies, memset, symbols, events, device queries and intrinsics, through
    `cuda_runtime.h` only. It and `hip_memory` run with
    `CUDA4CPU_MEMCPY_DIRECTION=error`, to check the errors of copies in the
    wrong direction.
  - `memcpy_direction_{warn,error,ignore}`: those copies in each mode (warn
    copies and reports each mistake once)
  - `symbol_address_rejected`: a compile-only test. Passing `&symbol` to
    `cudaMemcpyToSymbol` must fail with the static_assert message.
  - `events`: event timing
  - `fp16` (`fp16.cu`): half precision against an exact reference, a table
    of every half decoded independently of the header. Every half's round
    trip, float conversions in all four modes around every rounding
    boundary, a million random add/sub/mul/fma (exact as `__int128`
    multiples of 2^-48) and div/sqrt (through 64-bit `long double`), the
    special values, and kernels with `half2`, shuffles and atomics.
  - `bf16` (`bf16.cu`, with `-frounding-math`): bfloat16 the same way, with a
    table of every bfloat16 as a `long double`. Operations are rounded to odd
    in `long double` (toward zero, with the inexact flag) and then to
    nearest, which is exact. A product on a tie with the smallest addend
    checks `__hfma`'s rounding to odd.
  - `fp8` (`fp8.cu`): CUDA's and AMD's 8-bit floats against each format's
    256 codes decoded from its widths, rounded to nearest even, with each
    vendor's rules for NaN, infinity and overflow written out in the test.
    Every value, midpoint and their neighbors, from double, float, half and
    bfloat16, E8M0 in both rounding modes, the classes, pairs and
    quadruples, and conversions in a kernel.
  - `thrust_host` (`thrust_host.cpp`): Thrust in a C++ source that includes
    it before `cuda_runtime.h` takes the OpenMP backend too.
    `thrust_future_rejected` (`thrust_future.cpp`): the CUDA system's futures
    stop with the overlay's error.
  - `thrust_{c++,nvcc}` (`thrust.cu`, with `CUDA4CPU_CCCL_DIR`, a CCCL
    repository or a toolkit's include directory, which CI fetches): NVIDIA's
    Thrust through each driver, `thrust::cuda::par.on(stream)` and the CUDA
    system's other names, `device_vector` and `device_malloc` memory as
    device memory (and `universal_vector`'s as managed), host-to-device
    copies into it under `CUDA4CPU_MEMCPY_DIRECTION=error`, a kernel on it,
    and `thrust::system_error`. In a build with sanitizers, they and
    `thrust_host` pass its `-fsanitize` options to the driver
    (`driver_test.cmake`'s `LINK_FLAGS` for the link step), so that the
    sanitizers' job runs them.
  - `cublas` (`cublas.cu`, with `CUDA4CPU_BLAS=builtin`) and `cublas_cblas`
    (with the CBLAS library `CUDA4CPU_TEST_CBLAS` names, by default the
    OpenBLAS CMake finds, which CI installs; failing if it isn't loaded):
    every routine in each type against a long double reference that builds
    each matrix from its storage, with every op, triangle, side and diagonal,
    strides (negative in level 1 and 2), larger leading dimensions, and NaN
    where the BLAS mustn't read; the mixed-precision products, the device's
    pointers, calls captured in a graph (scalars read when it runs, or when
    captured), copies, management and errors. `hip_blas` (`hip/blas.hip`):
    hipBLAS's and rocBLAS's names, enumerations, complex types and statuses.
  - `cufft` (`cufft.cu`): every transform type in both precisions, in one
    to three dimensions of odd and even lengths, forward and inverse, in
    place (padded) and out of place, in batches, through every way of
    making a plan, against a direct DFT in long double; the advanced layout
    (interleaved batches, a larger embedding, the 64-bit API), callbacks
    (from a `__device__` variable, with offsets and shared memory), a
    transform captured in a graph, and the errors. `hip_fft`
    (`hip/fft.hip`): hipFFT's names and callbacks, and rocFFT's
    descriptions (strides fastest first, offsets, scale factors),
    placements, execution infos and errors.
  - `curand` (`curand.cu`): XORWOW against reference streams (values 0, 1,
    2 and 1023 of six seeds and subsequences, and offsets), Philox's rounds
    against Random123's known answers, Sobol' points against Joe and Kuo's
    first ten in three dimensions and the last dimension's vectors, skipping
    ahead against stepping (values and subsequences, every generator), the
    host API's results against the device API's in the documented
    orderings, the moments of every distribution of every generator (device
    and host), equidistribution of Sobol' points (plain and scrambled), the
    errors, and per-thread states in kernels.
  - `complex` (`complex.cu`): cuComplex.h against `long double` arithmetic
    on random operands, the overflow and underflow its formulas avoid, and a
    DFT in a kernel
  - `async_copy` (`async_copy.cu`): copies into shared memory through a
    thread's pipeline, a block and its tiles (`cg::memcpy_async`), and a
    block's `cuda::barrier`, read by other threads after the wait; a barrier
    of half the block's threads with a completion function, over several
    phases, with a thread that drops out; double buffering through a
    pipeline the block shares (each thread's copy and the block's), and a
    warp of producers for the other threads, by count and by role, with
    `quit()` (`async_copy_random` runs it in random order); `<cuda/cmath>`
    and `cuda::std`.
  - `wmma` (`wmma.cu`): every type, shape and layout of A, B, C and D of
    `mma.h` against an exact host reference (small integers, and tf32
    inputs with low bits that must be ignored), fragments changed element by
    element (A and B, each shape, column-major too), 16 warps per block in
    several blocks, reading a neighbor's element right after
    `store_matrix_sync`, `satf`, `__float_to_tf32` (NaN too), CUDA's
    elements per lane, the fast
    half conversion against `__half2float` for every half, and the compute
    capability that `CUDA4CPU_COMPUTE_CAPABILITY=7.5` sets.
    `wmma_invalid_capability`: a wrong value is reported and ignored.
  - `stencil{2,3}d`: shared memory, `__constant__` and `__syncthreads`, checked
    against a host reference
  - `vectorize` (`vectorize.cu`): kernels without barriers (odd block sizes,
    2D and 3D blocks, bounds checks, early returns, large arguments).
    `vectorize_vectorized`, and `*_vectorized` copies of a few other tests
    and samples, build them with `CUDA4CPU_VECTORIZE_THREADS` and
    `-march=x86-64-v3`, with Clang on a machine with AVX2
    (`CUDA4CPU_HOST_HAS_AVX2`).
  - `samples/*.cu`: ten unmodified CUDA programs, built with
    `cuda4cpu_add_cuda_sources` and checked against a host reference.
    Five use kernel features (reduction, matmul, histogram, scan, nbody, which
    also print timings). Five use the runtime API like real code (vector_add,
    async_api, device_query, managed_add, softmax).
  - `rewrite/features.cu` (+ `features.cuh`): every launch form and
    `extern __shared__` placement, checked at run time, including that
    `__LINE__` matches the original file. Update its expected line if you
    edit the file above that check.
  - `schedule_{forward,reverse,warp_reverse,random,warp_random,mixed}`:
    kernels with a missing `__syncthreads()` or `__syncwarp()` that the
    default order hides and the others expose
  - `divergent_barrier_{warn,ignore,error}` and
    `divergent_warp_{warn,mask,ignore,reduction}`: the divergent barrier and warp
    operation checks in each mode (error mode must abort with a single
    report). `divergent_barrier_later`: one thread diverges after every thread
    has started, and the report must name its line numbers.
    `divergent_barrier_group`: `__syncthreads()` and a cooperative group's
    `sync()`, which the report names.
  - `gdb` (`gdb_test.cmake`, if gdb is installed): a breakpoint conditioned on
    `$threadIdx("x")`, the built-in variables, a backtrace that ends where
    the fiber started, listing the block's threads (`cuda4cpu threads`), and
    switching to a suspended CUDA thread (`cuda4cpu thread`)
  - `rewrite_unit` (`rewrite/test_rewrite.py`): exact rewriter output, the
    syntax that must stay untouched, errors, and shadow headers with depfiles
    (system headers' copies too).
  - `driver`: builds `samples/vector_add.cu` with the build-tree
    `cuda4cpu-c++`, in one step and with separate compile and link, with its
    default compiler and `CXX` set to the driver itself, and to `-o /dev/null`. `driver_hipcc` and
    `driver_x_hip` build a HIP `.cpp` file with `cuda4cpu-hipcc` (and an
    AMD-only option) and with `cuda4cpu-c++ -x hip`. `driver_nvcc` builds it
    with `cuda4cpu-nvcc` and nvcc's options for the GPU, and
    `driver_nvcc_options` (`driver/test_nvcc.py`) checks the translation of
    nvcc's options (with `--dryrun`), its steps (`-dc`, `-dlink`, `-lib`) in
    a build that runs, dependency files in each form naming the original
    files, and the toolkit: its `bin/nvcc`, and a program that
    the host compiler links with `-lcudart`.
  - `mcp_server` (`mcp/test_mcp.py`): cuda4cpu-mcp driven over stdio:
    the protocol (initialize, version negotiation, errors), the tools'
    titles, annotations and output schemas (every call's `structuredContent`
    is checked against its tool's `outputSchema`), each tool, and
    `check` on programs with known bugs (the `examples/bugs` programs, a
    divergent barrier, a copy in the wrong direction, signed overflow, a
    leak, a read of memory never written, a failure, a hang, varying
    output), each found at its line, and nothing in
    a correct program; and `test_kernel` on correct and wrong kernels
    (mismatches by index, an order-dependent kernel, an overflow inside an
    allocation's rounding, templates, HIP, invalid requests).
  - `check_command` (`check/test_check.py`): `cuda4cpu-check` on the
    `examples/bugs` programs and a correct sample, from sources and built
    already, the program's arguments after `--`, compiler options, the JSON
    and GitHub formats (annotations at the line, the job summary), a program
    not built with cuda4cpu, and the usage errors and exit codes.
  - `driver_hipcc_tools` (`driver/test_hipcc.py`): `hipconfig`'s answers,
    `hipcc --version`, the `HIPCC_*` variables, `--emit-static-lib`, a
    program the host compiler links with `-L<toolkit>/lib -lamdhip64`, and
    HIP's AMD platform: the switch and the environment variable, the GPU
    `--offload-arch` names, NVIDIA's by default, and the errors (another
    GPU, two, wave64, an unknown platform), RDNA4's names, and a launch in a header that
    `-I` finds, and in one that `-isystem` and a computed include find (it
    stays a system header under `-Werror`).
  - `cmake_language_{cuda,hip}` (`cmake-language/`): projects written for
    CMake's CUDA language (`find_package(CUDAToolkit)`, a static library
    with separable compilation, a C++17 `.cpp` file that includes
    `cuda_runtime.h`, programs linked with `CUDA::curand`, `CUDA::cublas` and `CUDA::cufft`) and HIP language, configured with the toolkit's
    toolchain file, built and run. A second build must do nothing, and
    touching a local header (`saxpy.cuh`) must recompile its source.
  - `hip/` (through `cuda4cpu_add_hip_sources`, HIP names only):
    `hip_runtime` (errors and their names, device queries and attributes,
    host memory, driver-API copies and memsets, symbols, `hipStreamDefault`
    and `hipStreamPerThread`, pools, `hipLaunchKernel`, capture),
    `hip_memory` (pointer attributes of every kind of allocation, frees of
    pointers hipMalloc didn't return, memory range attributes after advice
    and prefetches, virtual memory mapped at two addresses, faulting until
    access is set and shared through a file descriptor, contexts, and
    `hipExtLaunchKernelGGL`/`hipExtLaunchKernel` with events),
    `hip_kernels` (every `hipLaunchKernelGGL` form, `HIP_DYNAMIC_SHARED` in a
    kernel and at namespace scope, mask-less warp functions with widths,
    cooperative groups, bit, clock and atomic intrinsics, bfloat16 through
    `hip_bf16.h`, complex numbers through `hip_complex.h`, the platform
    macros) and `hip_template_launch` (`HIP_TEMPLATE_KERNEL_LAUNCH`, in a
    `.cpp` file, with `hipExtLaunchKernelGGL` too).
    `hip_amdgcn` (`hip/amdgcn.hip`, built with `__HIP_PLATFORM_AMD__` and
    `__gfx1101__`): the AMD platform's macros and device properties,
    dispatch IDs, every lane operation and DPP control against tables from
    the ISA with three sets of exited lanes (outside EXEC), rocPRIM's DPP
    scan and reduction, a spin-wait with `s_sleep`, the integer,
    floating-point and atomic builtins, and what else rocPRIM uses:
    `hip_bfloat16`, the `unsigned long` atomics (called as `::atomicAdd`),
    `__hip_atomic_*`, `HIP_vector_type`, `hipStreamGetDevice` and
    `__amdgcn_processor__`. `hip_amdgcn_rdna4` (`hip/amdgcn_rdna4.hip`,
    `__gfx1201__`): RDNA4's macros and properties, the split barrier, the
    fp8/bf8 conversions against references written apart (every code
    decoded from its widths, nearest by search, stochastic rounding's closed
    form, on every code, midpoint and neighbor and 20000 random floats), and
    buffer resources in each out-of-range mode, with the scalar offset,
    dword by dword (Clang), the lane as index, stores and atomics.
    `hip_amdgcn_wmma` (`hip/amdgcn_wmma.hip`, Clang only): every WMMA
    and SWMMAC builtin against an exact host product, with fragments packed
    by the test's own layouts (the calculator's register and bit formulas),
    and the 16-bit rounding blocks, bfloat16's truncation, staged clamp,
    RDNA3's copy in each half, and C's other halves with `opsel`.

## How execution works (read before touching `launch.hpp`)

- `launch(kernel, ...)` returns a `grid_launcher<Args...>`, and
  `launch(callable, ...)` returns a `callable_launcher<F>` (that's what the
  rewriter emits, with a lambda that calls the kernel). Their `call(args...)`
  stores the callable and the arguments (a `std::tuple`) in a
  `detail::kernel_call<F, Stored...>`. That type provides the two thread loops
  instantiated for it, `run_direct` and `run_one`, and `detail::run_grid`
  runs the blocks in an `omp for schedule(dynamic, chunk)` loop. `chunk_size`
  makes about 128 contiguous chunks per OS thread, so that they finish close
  together, but chunks of at least 10 µs, from the time per block of the
  launch site's previous launch (`kernel_call::block_time`, which `run_grid`
  measures), and never more than 8 per OS thread, the size of a site's first
  launch. With 8 chunks per thread, OS threads waited for the last chunk
  for 5 to 9% of `scan`'s time; with chunks of one block, tiny blocks spent
  as long taking them as running them. `guided` scheduling was rejected:
  libgomp's first chunk is 1/16 of the grid, and blocks of decreasing cost
  took twice as long. The parallel region has at most one OS
  thread per block, and a single-block grid runs on the calling thread
  without one: waking the OpenMP threads costs about 2 µs, 5x an empty
  256-thread block. With a lambda, the kernel is known at
  compile time and gets inlined into the loop: rewritten vecadd matches a
  plain OpenMP loop, while launching through a function pointer costs about
  1.3x.
- An OS thread that gets blocks calls `thread_block::acquire`, which returns a
  `thread_block` from a small `thread_local` cache keyed by block shape and
  stack size. Creating one maps its stacks.
- Contexts (`fibers::context`). On x86-64 a context is just a stack pointer:
  `cuda4cpu_switch_context` pushes rbp, rbx and r12–r15, swaps the stack
  pointer, and pops. `initial_frame` (for `start_fiber` and the fast paths'
  `resume_point`) writes a fresh frame at the top of the stack: six zeroed
  registers plus `cuda4cpu_fiber_trampoline` as the return address. The
  trampoline aligns the stack, marks the call stack's end
  (`.cfi_undefined rip`) and calls `fiber_access::start()` →
  `fiber_main()`. With `CUDA4CPU_PORTABLE_CONTEXT`, or on other
  architectures, a context is a `jmp_buf`, and each fiber's entry point is
  captured once at creation through `makecontext`.
- `execute` runs one block. It always starts in **direct mode**: `fiber_main`
  runs on fiber 0's stack and calls `run_direct`, which loops over the
  threads calling the kernel directly. With no barriers there are no switches
  at all. In the default order the loop iterates over z, y and x, and stores
  only `threadIdx`: `cur_`, `pos_` and the lane aren't kept up to date, and
  `promote()` and `lane_id()` compute them from `threadIdx`
  (`direct_thread()`). That made a CUDA thread that only checks bounds go from
  2.3 to 0.9 ns. With `CUDA4CPU_SCHEDULE`, `next_direct_thread()` moves to
  the next thread in the order and sets them all.
- With `CUDA4CPU_VECTORIZE_THREADS`, Clang vectorizes the direct-mode loop
  over x for kernels without barriers or calls it can't inline, as if the
  CUDA threads were the iterations of a SIMD loop. Otherwise `run_threads`
  disables it with a pragma. The bounds check (`if (i < n)`) needs masked
  loads and stores, so only with AVX2 or later (`-march=x86-64-v3`, or
  `native`). `microbench_vectorized` (Clang, `-march=native`) runs a 2D
  stencil at 0.56 ns per element instead of 1.25, and a polynomial at 0.52
  instead of 3.9. It's off by default because of masked accesses: the
  threads out of bounds still issue them, each one to an unmapped page takes
  a microcode assist, and on a Ryzen 8845HS those masked off still cost the
  bandwidth of their cache lines. rocm-examples' sequential_kernel_execution
  launches 2^30 threads for 2^25 elements, and went from 9.3 s to over 120;
  no program of the compatibility suite got measurably faster.
  Three things make the loop vectorizable, and help it without vectorizing
  too:
  - The built-in variables are copied into a `detail::builtin_dim3` by a
    constructor. A function returning a `dim3` returns x and y packed in one
    register, and Clang read them with a 64-bit load that didn't match the
    store of `threadIdx.x`: the stencil went from 9.9 to 1.3 ns.
  - `run_direct_impl` copies small, trivially copyable arguments to its
    stack, so that the kernel's stores can't change them and they are loaded
    once per block.
  - The check for a barrier comes first in the loop over x, and once more
    after it. At the end of the body, after the kernel's stores, only
    Clang's `-O3` moved it out of the loop. sequential_kernel_execution went
    from 9.3 to 6.1 s at `-O2`.

  GCC doesn't vectorize the loop: it won't move the store of `threadIdx.x`
  out of the loop, because the kernel's stores might write `Vars_`, and its
  vectorizer rejects a store to the same address in every iteration.
- The first `__syncthreads()` or warp function calls `promote()`: threads
  before `cur_` are finished, and the current thread stays on fiber 0's stack
  (its own stack is unused for that block).
- In fiber mode, the scheduling state is a `warp_state` per warp, 32 bytes so
  that a scheduling decision reads one cache line: 32-bit lane masks `live`,
  `started`, `block_wait`, `warp_wait`, `tile_wait` (at the barrier of a tile
  larger than a warp) and `converge_wait` (in `__activemask()`, also in
  `warp_wait`), plus the pending tile's range of warps. Keeping them together
  matters: as separate vectors, shuffles were 18% slower. A thread can run
  when it is live and not waiting. A waiting thread saves itself in `ctx[i]` and jumps to
  the next runnable thread in index order (`next_runnable`). A thread that
  hasn't started begins from `start[j]`.
- `syncthreads()`, `warp_op()`, `interleave()` and `finish_current()` first
  try a fast path, when `fibers::fast_next()` finds that the next thread in
  index order can run (and `fast_switch`: default order, assembly context, no
  ASan). That's the thread the general path would pick. Since it hasn't
  arrived, this arrival can't release anything, as long as nothing else
  waits in the thread's warp (a warp operation or a tile barrier, which leave
  out lanes at `__syncthreads()`), the barrier is at the same call as the
  previous one, and for a warp operation, the next lane is in the warp and
  the mask. The fast path sets one mask bit and `threadIdx`, and calls
  `cuda4cpu_switch_context` with `fibers::resume_point()`, which writes the
  initial frame of a thread that hasn't started. `syncthreads()` tail-calls
  it, so the resumed thread returns straight into the kernel. Everything else
  goes to the `[[gnu::noinline]]` general paths, `wait_at_barrier()` and
  `wait_at_warp_op()`, which keep the fast ones free of their prologues. A
  barrier went from 213 to 120 instructions per thread, and from 24 to 14 ns
  on 16 OS threads. Each condition has a test that fails without it:
  `barriers` (`barrier_rounds`), `warp` (`branch_then_barrier_rounds`),
  `cooperative_groups` (`tile_then_barrier`, `tile_with_returns`) and
  `divergent_barrier_later`.
- `__syncthreads()` is released when `block_arrived == live_count`. A warp
  function records its kind, mask, value and source lane, and is released by
  `try_release_warp` once every participating lane is in `warp_wait`. The
  releasing lane computes every lane's result. Participants are the live lanes
  in the mask, minus lanes in `block_wait` or `tile_wait`, which are in
  another branch. Lanes in `converge_wait` haven't arrived yet.
- `__activemask()` (and `coalesced_threads()`) is the `op_converge` warp
  operation, keyed by its call site. It is released once every live lane that
  isn't at a barrier is in `warp_wait`, whatever it waits for, and returns the
  lanes waiting at the same call site. Of the pending calls, the one
  completed (`release_converge`) is the one a GPU would run first
  (`runs_first`): in the same file, the earlier line, since a branch's or
  a loop's body comes before the code after it; else the call a lane began
  waiting at first. Lanes after a branch then wait for the branch's lanes,
  and lanes that left two branches meet at the calls after them, in every
  thread order (`hip_amdgcn`'s `branches` and `reconverge`): completing the
  call of the lane that arrived last, as before, split them by when they
  had arrived. The line comes back from the site's bits 47 and up
  (`detail::call_site`). This can't deadlock with other warp
  operations, which wait for converging lanes: those only need everyone to be
  blocked. The rare operations (matches, converge) are `[[gnu::noinline]]`
  methods of `fibers`, out of `try_release_warp`'s hot path.
- A tile barrier (`sync_warps`) is released when every live thread of its
  warps that isn't at `__syncthreads()` is in `tile_wait`.
- `grid_group::sync()` is a `__syncthreads()` that sets `grid_pending`;
  `release_block()` then waits at the launch's `std::barrier`
  (`kernel_closure::grid`) before releasing the block. Only
  `cudaLaunchCooperativeKernel` sets it: `run_grid_cooperative` runs each
  block on its own OS thread (OpenMP, or `std::jthread` when OpenMP can't
  promise one thread per block), and a block that returns drops out of the
  barrier.
- `loop_tick()` decrements `Vars_.tick`; at 0, `interleave()` promotes the
  block if needed and switches to the next runnable thread, which runs
  `slice_` iterations before the next switch. `execute()` sets `slice_` per
  block from the kernel's `interleave_tuner` (a static member of each
  `kernel_call` instantiation, so one per launch site): the first blocks try
  `interleave_slices` (4, 8, 16, off) one after another (`begin_trial`), and
  the lowest median of 15 blocks decides. A block counts only if no block of
  another candidate ran at the same time, and if it isn't its
  `thread_block`'s first, or first in fiber mode: those take the page faults
  of its stacks. A candidate is rejected once 3 of its blocks take more than
  twice the best median so far, which is why off comes last: in
  `alignedTypes` its blocks took up to 30 times longer. Before, the fastest
  of 3 blocks per candidate, run next to blocks of the other candidates,
  made Rodinia's streamcluster take 11 to 22 s from run to run. A grid-stride
  copy went from 199 to 35 ms, and page walks per thousand instructions from
  297 to 1 in `cuda-samples/alignedTypes`. `CUDA4CPU_INTERLEAVE` fixes the
  slice.
- Releases are rechecked whenever the set of lanes being waited for shrinks:
  when a thread returns, or starts waiting at `__syncthreads()`, at a tile
  barrier, or (for `__activemask()`) at any warp operation. That is why
  early returns don't block barriers, and why no barrier can deadlock.
  `deadlock()` is an internal consistency check.
- `threadIdx`, `blockIdx`, `blockDim` and `gridDim` are stored in
  `thread_block::Vars_`, which `set_current_thread()`, `execute()` and the
  direct-mode loop keep up to date. The getters return the storage by
  reference, and the macros copy it (see vectorization above). The
  lane is computed from `threadIdx` and `blockDim`, and so is gdb's
  `$laneid()`.
- `__shared__` is `static thread_local`. That's correct only because a block
  always runs to completion on one OS thread.

## Gotchas

- Keep every `setjmp`/`longjmp`/`ucontext` use in `lib/cuda4cpu.cpp`. The
  fortified `longjmp` aborts with "longjmp causes uninitialized stack frame",
  and the library is built with `-U_FORTIFY_SOURCE` PRIVATE so that consumers
  don't need it. The same goes for `CUDA4CPU_HANDLE_VALGRIND`, which must not
  affect the header layout.
- `Current_` and `Vars_` are `__thread`, not `thread_local`, and `Vars_` is a
  trivial type (`raw_dim3`). GCC makes every access to an `extern
  thread_local` from another file call a TLS initialization check, which
  more than doubled the cost of reading `threadIdx`. Check the kernel's
  assembly after touching them.
- A barrier costs about 120 instructions per thread on the fast path, and
  `perf annotate` is the way to find waste in it. Keep error paths out of
  the scheduler's frames (`report_divergent_barrier` is `[[gnu::noinline, gnu::cold]]`; inlined, it
  gave `check_barrier_site` a 200-byte frame with a stack protector), and
  divisions out of `next_runnable`. `switch_to_thread` prefetches the saved
  frames of the thread after `to`: a block's stacks rotate through more memory
  than L1 holds, and the resumed fiber's first loads missed.
- Change `cuda4cpu_switch_context` and `fibers::initial_frame` together,
  because they share the frame layout. Test both context implementations (CI has a
  `portable context` job).
- Never resume a fiber that is `finished`. Its kernel frame has returned, and
  its context was saved into `discarded`. With the fallback, resuming it
  would return from `fiber_entry`, which ends the process
  (`uc_link == nullptr`).
- Stacks come from one `mmap` with a guard page below each stack, installed
  with `MADV_GUARD_INSTALL` (Linux 6.13+), or `mprotect` on older kernels.
  `mprotect` takes the address-space lock for writing and splits the mapping:
  OS threads creating fibers in parallel serialize on it (a 1024-thread block
  launch was 6× slower), and each fiber costs two mappings against
  `vm.max_map_count`.
  Each stack top is shifted by `(i % 64) * 64` bytes, because aligned stacks
  thrash the L1 cache sets on every switch: about 15% on stencil3d.
- `-fno-semantic-interposition` lets the scheduler helpers inline into each
  other. Without it they are PLT calls, which made each switch about a third more
  expensive.
- The stack size is read in `grid_launcher::call` (header side) from
  `detail::stack_size` and passed to `acquire`. Don't read it from the library.
- The `makecontext` trampoline passes a pointer as two 32-bit ints, which
  assumes a 64-bit platform.
- `extern __shared__ T name[];` can't work: `__shared__` expands to
  `static thread_local`, and no definition could be sized at launch time.
  Users write `T *name = dynamic_shared<T>();` instead.
- glibc 2.41+ declares the C23 `rsqrt`/`rsqrtf` globally, so `math.hpp` only
  defines its own when the C library doesn't. Otherwise the call is ambiguous
  under `using namespace cuda4cpu`.
- Header functions must stay `inline` (or templates). A non-inline definition
  causes duplicate symbols when `libcuda4cpu` is linked statically.
- Never include `<numa.h>` from public headers. libnuma is an optional,
  PRIVATE dependency, guarded by `CUDA4CPU_HAVE_NUMA`.

- `cuda_runtime.h` defines the include guards of CUDA's own headers
  (`__CUDA_RUNTIME_H__`, `__DRIVER_TYPES_H__`), because code such as the CUDA
  samples' `helper_cuda.h` tests them before using the runtime API.
- CUDA's `min`/`max` overloads are declared as `(min)`/`(max)`, so that
  programs that define `min`/`max` macros don't break them.
- glibc's `<math.h>` declares `__expf`, `__sinf`, `__powf`, ... without
  exporting them, so they don't link. `math.hpp` defines them as
  `extern "C" inline` at global scope, which completes those declarations.
  Defining them in a namespace instead would make unqualified calls ambiguous.
  The same applies to `rsqrtf` with glibc 2.41+.
- The intrinsics with a rounding mode (`__dadd_rd`, `__float2int_ru`, ...)
  set only the SSE rounding mode in MXCSR on x86-64 (`detail::rounded`):
  `fesetround` also sets the x87 control word and cost over 100 ns per
  call, 95% of `interval`'s run time. The fma variants still use
  `fesetround` unless `__FMA__` is defined, because glibc's software fma
  reads the x87 mode. The operands and the result go through an empty
  `asm volatile` (`detail::opaque`) between the changes of mode: the
  compiler doesn't know the mode is an input, and GCC, ignoring volatile
  casts, reused `__int2float_rd(16777217)`'s conversion for `_ru`.
  `tests/runtime` checks every variant against `fesetround` on random
  operands.
- `gridDim` and `blockDim` are object-like macros, so any struct field with
  those names breaks. CUDA's `cudaKernelNodeParams` has them: ours are named
  `cuda4cpu_gridDim`/`cuda4cpu_blockDim`, and the rewriter renames member
  accesses, and variables the program declares with those names. Name new
  fields like that if a CUDA struct needs them (`cudaLaunchConfig_t` does).
- Kernel nodes and `cudaLaunchKernel(const void *)` find a kernel's binder in
  a registry keyed by address, filled by `kernel_address()`. Launches of a
  typed function pointer don't need it.
- Graph allocations are `mmap(PROT_NONE)` ranges, committed with `mprotect`
  while allocated (`graph_allocation`). So `cudaFree`, `cudaFreeHost` and
  `cudaFreeAsync` go through `detail::free_memory` in the library, which
  checks the graph registry (skipped while there are no graph allocations)
  before `release_allocation`.
- `lib/memory.cpp` keeps a registry of every allocation (`allocate_aligned`
  records it with its `memory_kind` and flags), registered host memory and
  mapped virtual memory, by start address. `cudaPointerGetAttributes` and
  HIP's pointer functions look up any pointer into them
  (`find_allocation`, which then asks `graphs.cpp` for graph allocations),
  and `cudaFree`/`cudaFreeHost` reject pointers that aren't the start of an
  allocation, as CUDA does. Allocations are rounded up to
  `allocation_alignment` (256 bytes); under AddressSanitizer (weak
  `__asan_poison_memory_region`), `allocate_aligned` poisons the rest and
  `release_allocation` unpoisons it before freeing, so an access just past
  the end is a `use-after-poison` instead of going unnoticed. The unified
  memory hints are kept there too, as disjoint ranges of pages that updates
  split: they cover whole pages, and a new allocation erases the hints left
  on its pages. The state is never
  destroyed, because static objects may free memory after `main` returns.
- HIP's virtual memory: physical memory is a `memfd` (`vmm_allocation`,
  reference-counted by its handle and its mappings), a reserved range is a
  `PROT_NONE` mapping, and `hipMemMap` maps the `memfd` over it with
  `MAP_FIXED`, still `PROT_NONE` until `hipMemSetAccess`. Unmapping maps an
  anonymous `PROT_NONE` range back, so the addresses stay reserved.
- An executable graph copies its nodes (kernels are shared `bound_kernel`s),
  so the graph can be destroyed right after instantiation, as CUDA allows.
  `exec_node::origin` keeps the graph node pointer only as a key for
  `cudaGraphExec*NodeSetParams` and updates; it may dangle.
- `clock()` can't be overloaded (it's the C function, and `std::clock` must
  keep working), so the rewriter replaces device calls. `clock64()` and
  `device_clock()` count at `clockRate`, from `steady_clock`.
- Copies and memsets go through `detail::copy_bytes`, `copy_rows` and
  `fill_rows` in the library, which split those of 4 MB or more across the
  OpenMP threads (at least 2 MB each, and none inside a parallel region).
  Copying into a fresh allocation is bound by page faults, which threads
  take in parallel: 256 MB goes from about 180 ms to 30 ms. Overlapping
  copies stay one `memmove`.
- Allocations go through `detail::allocate_aligned` in the library, which
  also records them. When inline, GCC may elide an allocation whose result
  is never dereferenced, and treat it as successful.
- Runtime calls that fail must return the error through
  `detail::record_error(err)`, which also makes it the thread's last error.
  `grid_launcher::call` rejects configurations outside CUDA's limits with
  `cudaErrorInvalidConfiguration`.
- Don't define `__noinline__` as a macro: libstdc++ uses
  `__attribute__((__noinline__))`.
- `cudaStreamDefault` (and `cudaStreamNonBlocking`) are macros for `0x00`,
  as in CUDA: code passes `cudaStreamDefault`/`hipStreamDefault` where a
  stream goes, which needs a null pointer constant. An enumerator doesn't
  convert to a pointer. `cudaStreamPerThread` is a `thread_local` stream per
  OS thread, which `cudaStreamDestroy` refuses.
- HIP sources get `-include cuda_runtime.h`, like `.cu` files, not
  `hip/hip_runtime.h`: programs define `HIP_TEMPLATE_KERNEL_LAUNCH` before
  their own `#include <hip/hip_runtime.h>`, which an implicit include would
  preempt. Clang's HIP mode doesn't include it either.

- Debugging settings come from the environment, read once in `settings`:
  `CUDA4CPU_SCHEDULE` (forward, reverse, warp_reverse, random[:seed],
  warp_random[:seed], mixed[:seed]),
  `CUDA4CPU_DIVERGENT_BARRIERS` (warn, error, ignore) and
  `CUDA4CPU_INTERLEAVE` (auto, off, or a number of loop iterations).
  `CUDA4CPU_COMPUTE_CAPABILITY` (major.minor; 6.0 by default) is read in
  `get_device_properties`, for programs that check it before using
  `mma.h`. `CUDA4CPU_MEMCPY_DIRECTION` (warn, error, ignore) is read in
  `lib/memory.cpp`, by `check_copy_direction`, which checks a copy's pointers
  against the registry of allocations, and so are `CUDA4CPU_INIT_MEMORY` (a
  byte that `initialize_allocation` fills new allocations with, graph
  allocations each time they're committed) and `CUDA4CPU_LEAK_CHECK` (warn,
  ignore). With leak checks on, `allocate_aligned` and graph allocations
  keep the `backtrace()` of the call (`record_call_stack`), and the report
  runs `llvm-symbolizer --output-style=GNU` (or the latest
  `llvm-symbolizer-N` on the `PATH`, as LLVM's Debian packages name it) or
  else `addr2line`, which print the same, on the program's frames, in
  batches (binutils 2.42's `addr2line` names the rewriter's copy of a
  source in Clang's unoptimized DWARF 5): the first that
  isn't cuda4cpu's, by its function's namespace or its file, whose path
  ends in `cuda/memory.hpp` or `hip/hip_runtime_api.h` (inlined and
  static functions have no namespace in the debug information; the path,
  not the disk, because headers move and `-ffile-prefix-map` changes the
  start). Without lines, the report names the function, or the object and
  offset. The public signatures stay CUDA's: no `std::source_location`
  parameters on the allocation functions (nor on any CUDA or HIP function:
  see `__syncthreads()` below for the macros that pass a call's line). They are `[[gnu::noinline]]`, so
  that the program's call has its own line: Clang at `-O1` and above loses
  where an inlined call was when it unrolls or merges it, and the report
  then names only the function. `report_leaks` is a `[[gnu::destructor(101)]]` of
  the library: it runs after the program's static destructors, which may
  free memory, and with a priority, after its destructor functions when
  linked statically. So the registry of graph allocations is never
  destroyed, like the allocations'.
- Running order: with `CUDA4CPU_SCHEDULE` other than forward, `order_` points
  to a permutation (`fibers::order`, inverse in `position`), which
  `fill_order` builds. `reverse` and `warp_reverse` fill it once per
  thread_block. `random` and `warp_random` refill it for every block from the
  identity, shuffled with the seed and the block index, so a block's order
  doesn't depend on the blocks its OS thread ran before. `mixed` picks one of
  reverse, warp_reverse, random and forward per block (by its linear index);
  a forward block sets `order_` to nullptr and gets the fast paths back.
  Direct mode walks it with `pos_`. `promote()` marks `order_[0..pos_)` as
  finished, and `next_runnable_after()` follows the order. Anything that
  reasons about which threads ran in direct mode must use the order, not
  `t < cur_`: `warp_live_mask` once got this wrong, and `__activemask()` before
  the first barrier gave wrong lanes in random order. Run the tests with
  `CUDA4CPU_SCHEDULE=random:<several seeds>` after scheduler changes. Direct mode runs on
  the stack of `order_[0]` (`direct_stack`), never stack 0, because a thread
  that hasn't started yet must not start on the stack the promoted thread is
  still using.
- A failed `assert()` calls glibc's `__assert_fail`, which the library
  defines too (`lib/cuda4cpu.cpp`): programs and their libraries find it
  before libc's, since libcuda4cpu comes first among their dependencies (or
  is linked in statically). Outside a kernel, it calls libc's
  (`dlsym(RTLD_NEXT)`). In one, `crash_report::failed_assert` prints CUDA's
  message (the MCP server's `DEVICE_ASSERT` pattern reads it), sets the
  sticky error (`detail::sticky_error()`, in the library) and ends the CUDA
  thread as a return does (`promote()` in direct mode, then
  `finish_current()`), abandoning its frames. `run_grid`,
  `run_grid_cooperative`, `execute()`, graph launches (and their kernel
  nodes), copies and memsets, and the runtime calls that report
  asynchronous errors check the sticky error; `cudaDeviceReset` clears it.
  In a crash rerun, a failed assert ends its thread without a second
  message.
- Crash reports (`detail::crash_report`): the first `thread_block::acquire`
  of a process installs handlers for `SIGSEGV`, `SIGBUS`, `SIGFPE`,
  `SIGILL` and `SIGABRT` (`SA_ONSTACK`, chaining to the handlers before
  them, AddressSanitizer's included), and the first of each OS thread an
  alternate signal stack, unless the thread has one. The report is written
  without allocating, once per process (`crash_reported`, which cuda4cpu's
  own aborts set first). `kernel_closure::site` is the launch's
  `std::source_location`, a defaulted argument of `launch()`, and the
  first argument of `cuda4cpu_cudaLaunchKernel`,
  `cuda4cpu_cudaLaunchCooperativeKernel` and `cuda4cpu_hipExtLaunchKernel`,
  which the macros with the CUDA and HIP names call. In direct mode,
  `threadIdx` can't be trusted: GCC and Clang keep it in a register and
  sink its stores out of the loop when nothing in the kernel can read it
  (a volatile store made a CUDA thread that checks bounds 45% slower with
  Clang). The stores are volatile only with AddressSanitizer
  (`CUDA4CPU_ADDRESS_SANITIZER`, in `set_index`): Clang adds its checks
  after moving the stores, and its reports named the wrong thread. So a fault in direct mode switches from the handler to
  `fibers::caller`, with the signal unblocked, and `execute()` runs the
  block again (`crash_report::rerun`) with every thread as a fiber
  (`fiber_main` promotes at once), where the library sets `threadIdx`
  before each switch. The repeated fault is reported with its thread; a
  block that doesn't crash again is reported without one. An abort is a
  call, before which `threadIdx` is stored, so it isn't run again, and
  neither are the sanitizers' errors, which `__sanitizer_set_death_callback`
  reports (GCC's UBSan runtime has its own copy of it, which cuda4cpu
  doesn't reach). `tools/cuda4cpu-mcp.in` reads the reports (`KERNEL_CRASH`)
  as `crash in a kernel` findings, or as the thread of a sanitizer's
  finding: keep its pattern in sync with the wording.
- `__syncthreads()` is a function-like macro passing `__FILE__` and `__LINE__`.
  The divergent barrier check compares them, not return addresses: the
  compiler inlines a lambda-launched kernel into both `run_direct` and
  `run_one`, so one call site has several addresses. `__activemask()`,
  `coalesced_threads()`, `cudaLaunchKernel`, `cudaLaunchCooperativeKernel`
  and `hipExtLaunchKernel` are macros too, for functions that take the call's
  place first (`defines.hpp`, `cooperative_groups.h`, `hip_ext.h`). The
  functions keep CUDA's and HIP's signatures, for code that takes their
  address or calls them as `(name)(...)`, which shares one place. A macro's
  expansion starts with a name in the same namespace, so `::cudaLaunchKernel(...)`,
  `cuda4cpu::__activemask()` and `cg::coalesced_threads()` keep working, and
  it must be defined after the function, or it would rename its definition.
  `cuda4cpu_activemask` and `cuda4cpu_coalesced_threads` are also brought to
  global scope by using-declarations, for unqualified calls in any namespace
  and for `::coalesced_threads()` after a using-declaration of it there.
  `coalesced_threads()` passes a `cooperative_groups::cuda4cpu_place`, so
  that argument-dependent lookup finds its function after
  `using cooperative_groups::coalesced_threads;` in another namespace.
  Like `__syncthreads`, the macros break members of the program's classes
  with those names. Never add parameters to CUDA's or HIP's functions.
- AddressSanitizer: `__sanitizer_start/finish_switch_fiber` are weak
  references, called only when the runtime is present. Every switch goes
  through `fibers::switch_to`/`start_fiber`, which call `sanitizer_leave` as
  the last thing before the raw switch. A context saved into `discarded`
  leaves its fake stack in `stack_fake_stacks[running_stack]`, and the next
  fiber started on that stack takes it in `sanitizer_started`. The fake stack
  may hold the caller's addressable locals, so nothing may touch them after
  `sanitizer_leave`; and destroying fake stacks instead of reusing them costs
  two mmap calls per CUDA thread. Every context records the stack it runs on
  (`stack_index`, set in `start_fiber` and `promote`).
- ThreadSanitizer isn't supported: GCC's libgomp synchronizes through raw
  futexes that it can't see, and modeling barriers for it requires keeping it
  out of the scheduler state and `Vars_`, which all CUDA threads share.
- The rewriter must never add or remove newlines, so that line numbers stay
  the same; it also prepends `#line 1 "<original path>"`. It copies the
  kernel expression, configuration and arguments verbatim, and never splits
  them at commas: that is ambiguous without a C++ parser (`a < b, c > d`).
  The lexer has to skip comments, string, character and raw-string literals,
  and digit separators (`1'000`).
- Shadow headers are written under `<output>.headers/<absolute original
  path>`, and the rewritten `#include` points to them with an absolute path.
  Without include directories (`cuda4cpu_add_cuda_sources` passes none),
  only quote includes that resolve relative to the including file are
  rewritten.

## Conventions

- C++23 with `CXX_EXTENSIONS OFF`; the target requires it through
  `target_compile_features(... cxx_std_23)`.
- Four-space indentation, snake_case for library types and functions, and CUDA
  names exactly as in the CUDA Runtime API.
- Every source file starts with the Apache-2.0 header and
  `SPDX-License-Identifier: Apache-2.0`.
- New public headers must be added to the `FILE_SET HEADERS` list in
  `lib/CMakeLists.txt`, or they won't be installed.
- Add a CTest test (in `tests/CMakeLists.txt`) for each new CUDA feature, and
  check results against a host reference.
- Changes to `main` go through pull requests. CI (`.github/workflows/ci.yml`)
  builds and tests with GCC and Clang in Debug and Release. Every job sets up
  with `.github/actions/setup`: packages from a cache of their `.deb` files
  (installed with `dpkg`, without `apt-get update`, keyed by the runner image)
  and the job's ccache directory, which `.github/actions/save-ccache` saves
  at the end. A pull request starts from `main`'s caches. Add a package to a
  job's `packages`, not with `apt-get`.
