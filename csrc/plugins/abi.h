#ifndef TYLOINFER_PLUGIN_ABI_H
#define TYLOINFER_PLUGIN_ABI_H
#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define TYLOINFER_PLUGIN_CALL __cdecl
#define TYLOINFER_PLUGIN_EXPORT __declspec(dllexport)
#else
#define TYLOINFER_PLUGIN_CALL
#define TYLOINFER_PLUGIN_EXPORT __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define TYLOINFER_PLUGIN_ABI 1u
#define TYLOINFER_PLUGIN_CUDA 1u

/* All memory and streams belong to the host. No C++ objects cross this ABI.
   Launch results: 1 = submitted, 0 = unsupported without side effects,
   -1 = failed; the host must not retry a failed launch through another kernel. */
typedef struct TyloInferPluginHostV1 {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t cuda_runtime_major;
    uint32_t pointer_bits;
    const char* (TYLOINFER_PLUGIN_CALL *environment)(const char* name);
} TyloInferPluginHostV1;

typedef struct TyloInferPluginV1 {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t backend;
    uint32_t cuda_runtime_major;
    const char* id;
    const char* version;
    /* Probe the current device before capture. It must not launch work. */
    int32_t (TYLOINFER_PLUGIN_CALL *probe)(char* error, size_t capacity);
    const void* (TYLOINFER_PLUGIN_CALL *get_interface)(const char* name, uint32_t version);
} TyloInferPluginV1;

typedef const TyloInferPluginV1* (TYLOINFER_PLUGIN_CALL *TyloInferPluginQuery)(
    const TyloInferPluginHostV1* host);

#ifdef __cplusplus
}
#endif
#endif
