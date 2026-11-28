//! Raw bindings to the HIP runtime (libamdhip64) and hipBLASLt.
//!
//! Only the functions and constants this crate uses are declared. Values
//! were checked against ROCm 7.2 headers (`hip/hip_runtime_api.h`,
//! `hip/driver_types.h`, `hip/library_types.h`, `hipblaslt/hipblaslt.h`,
//! `hipblas-common/hipblas-common.h`).

#![allow(non_camel_case_types, dead_code)]

use std::ffi::{c_char, c_int, c_uint, c_void};

pub type hipError_t = c_int;
pub type hipStream_t = *mut c_void;
pub type hipEvent_t = *mut c_void;
pub type hipModule_t = *mut c_void;
pub type hipFunction_t = *mut c_void;

pub const HIP_SUCCESS: hipError_t = 0;

pub type hipMemcpyKind = c_int;
pub const HIP_MEMCPY_HOST_TO_DEVICE: hipMemcpyKind = 1;
pub const HIP_MEMCPY_DEVICE_TO_HOST: hipMemcpyKind = 2;
pub const HIP_MEMCPY_DEVICE_TO_DEVICE: hipMemcpyKind = 3;

pub const HIP_STREAM_NON_BLOCKING: c_uint = 1;
pub const HIP_HOST_MALLOC_DEFAULT: c_uint = 0;

#[link(name = "amdhip64")]
unsafe extern "C" {
    pub fn hipGetErrorString(err: hipError_t) -> *const c_char;
    pub fn hipSetDevice(device: c_int) -> hipError_t;
    pub fn hipDeviceSynchronize() -> hipError_t;
    pub fn hipGetLastError() -> hipError_t;
    pub fn hipMemGetInfo(free: *mut usize, total: *mut usize) -> hipError_t;

    pub fn hipMalloc(ptr: *mut *mut c_void, size: usize) -> hipError_t;
    pub fn hipFree(ptr: *mut c_void) -> hipError_t;
    pub fn hipHostMalloc(ptr: *mut *mut c_void, size: usize, flags: c_uint) -> hipError_t;
    pub fn hipHostFree(ptr: *mut c_void) -> hipError_t;
    pub fn hipMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        size: usize,
        kind: hipMemcpyKind,
        stream: hipStream_t,
    ) -> hipError_t;
    pub fn hipMemsetAsync(dst: *mut c_void, value: c_int, size: usize, stream: hipStream_t) -> hipError_t;

    pub fn hipStreamCreateWithFlags(stream: *mut hipStream_t, flags: c_uint) -> hipError_t;
    pub fn hipStreamDestroy(stream: hipStream_t) -> hipError_t;
    pub fn hipStreamSynchronize(stream: hipStream_t) -> hipError_t;

    pub fn hipEventCreate(event: *mut hipEvent_t) -> hipError_t;
    pub fn hipEventDestroy(event: hipEvent_t) -> hipError_t;
    pub fn hipEventRecord(event: hipEvent_t, stream: hipStream_t) -> hipError_t;
    pub fn hipEventSynchronize(event: hipEvent_t) -> hipError_t;
    pub fn hipEventElapsedTime(ms: *mut f32, start: hipEvent_t, stop: hipEvent_t) -> hipError_t;

    pub fn hipModuleLoadData(module: *mut hipModule_t, image: *const c_void) -> hipError_t;
    pub fn hipModuleUnload(module: hipModule_t) -> hipError_t;
    pub fn hipModuleGetFunction(function: *mut hipFunction_t, module: hipModule_t, name: *const c_char) -> hipError_t;
    pub fn hipModuleLaunchKernel(
        f: hipFunction_t,
        grid_x: c_uint,
        grid_y: c_uint,
        grid_z: c_uint,
        block_x: c_uint,
        block_y: c_uint,
        block_z: c_uint,
        shared_mem_bytes: c_uint,
        stream: hipStream_t,
        kernel_params: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> hipError_t;
}

// hipDataType (hip/library_types.h)
pub type hipDataType = c_int;
pub const HIP_R_32F: hipDataType = 0;
pub const HIP_R_32I: hipDataType = 10;
pub const HIP_R_16BF: hipDataType = 14;

// hipblas-common.h
pub type hipblasStatus_t = c_int;
pub const HIPBLAS_STATUS_SUCCESS: hipblasStatus_t = 0;
pub type hipblasOperation_t = i32;
pub const HIPBLAS_OP_N: hipblasOperation_t = 111;
pub const HIPBLAS_OP_T: hipblasOperation_t = 112;
pub type hipblasComputeType_t = c_int;
pub const HIPBLAS_COMPUTE_32F: hipblasComputeType_t = 2;

// hipblaslt.h
pub type hipblasLtHandle_t = *mut c_void;
pub type hipblasLtMatmulDesc_t = *mut c_void;
pub type hipblasLtMatrixLayout_t = *mut c_void;
pub type hipblasLtMatmulPreference_t = *mut c_void;

pub type hipblasLtMatmulDescAttributes_t = c_int;
pub const HIPBLASLT_MATMUL_DESC_TRANSA: hipblasLtMatmulDescAttributes_t = 0;
pub const HIPBLASLT_MATMUL_DESC_TRANSB: hipblasLtMatmulDescAttributes_t = 1;

pub type hipblasLtMatrixLayoutAttribute_t = c_int;
pub const HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT: hipblasLtMatrixLayoutAttribute_t = 0;
pub const HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET: hipblasLtMatrixLayoutAttribute_t = 1;

pub type hipblasLtMatmulPreferenceAttributes_t = c_int;
pub const HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: hipblasLtMatmulPreferenceAttributes_t = 1;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct hipblasLtMatmulAlgo_t {
    pub data: [u8; 16],
    pub max_workspace_bytes: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct hipblasLtMatmulHeuristicResult_t {
    pub algo: hipblasLtMatmulAlgo_t,
    pub workspace_size: usize,
    pub state: hipblasStatus_t,
    pub waves_count: f32,
    pub reserved: [c_int; 4],
}

#[link(name = "hipblaslt")]
unsafe extern "C" {
    pub fn hipblasLtCreate(handle: *mut hipblasLtHandle_t) -> hipblasStatus_t;
    pub fn hipblasLtDestroy(handle: hipblasLtHandle_t) -> hipblasStatus_t;

    pub fn hipblasLtMatmulDescCreate(
        desc: *mut hipblasLtMatmulDesc_t,
        compute: hipblasComputeType_t,
        scale: hipDataType,
    ) -> hipblasStatus_t;
    pub fn hipblasLtMatmulDescDestroy(desc: hipblasLtMatmulDesc_t) -> hipblasStatus_t;
    pub fn hipblasLtMatmulDescSetAttribute(
        desc: hipblasLtMatmulDesc_t,
        attr: hipblasLtMatmulDescAttributes_t,
        buf: *const c_void,
        size: usize,
    ) -> hipblasStatus_t;

    pub fn hipblasLtMatrixLayoutCreate(
        layout: *mut hipblasLtMatrixLayout_t,
        dtype: hipDataType,
        rows: u64,
        cols: u64,
        ld: i64,
    ) -> hipblasStatus_t;
    pub fn hipblasLtMatrixLayoutDestroy(layout: hipblasLtMatrixLayout_t) -> hipblasStatus_t;
    pub fn hipblasLtMatrixLayoutSetAttribute(
        layout: hipblasLtMatrixLayout_t,
        attr: hipblasLtMatrixLayoutAttribute_t,
        buf: *const c_void,
        size: usize,
    ) -> hipblasStatus_t;

    pub fn hipblasLtMatmulPreferenceCreate(pref: *mut hipblasLtMatmulPreference_t) -> hipblasStatus_t;
    pub fn hipblasLtMatmulPreferenceDestroy(pref: hipblasLtMatmulPreference_t) -> hipblasStatus_t;
    pub fn hipblasLtMatmulPreferenceSetAttribute(
        pref: hipblasLtMatmulPreference_t,
        attr: hipblasLtMatmulPreferenceAttributes_t,
        buf: *const c_void,
        size: usize,
    ) -> hipblasStatus_t;

    pub fn hipblasLtMatmulAlgoGetHeuristic(
        handle: hipblasLtHandle_t,
        desc: hipblasLtMatmulDesc_t,
        a: hipblasLtMatrixLayout_t,
        b: hipblasLtMatrixLayout_t,
        c: hipblasLtMatrixLayout_t,
        d: hipblasLtMatrixLayout_t,
        pref: hipblasLtMatmulPreference_t,
        requested: c_int,
        results: *mut hipblasLtMatmulHeuristicResult_t,
        returned: *mut c_int,
    ) -> hipblasStatus_t;

    pub fn hipblasLtMatmul(
        handle: hipblasLtHandle_t,
        desc: hipblasLtMatmulDesc_t,
        alpha: *const c_void,
        a: *const c_void,
        a_desc: hipblasLtMatrixLayout_t,
        b: *const c_void,
        b_desc: hipblasLtMatrixLayout_t,
        beta: *const c_void,
        c: *const c_void,
        c_desc: hipblasLtMatrixLayout_t,
        d: *mut c_void,
        d_desc: hipblasLtMatrixLayout_t,
        algo: *const hipblasLtMatmulAlgo_t,
        workspace: *mut c_void,
        workspace_size: usize,
        stream: hipStream_t,
    ) -> hipblasStatus_t;
}
