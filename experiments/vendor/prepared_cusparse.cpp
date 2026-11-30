#include <cuda_runtime_api.h>
#include <cusparse.h>
#include <cstdint>
#include <string>

struct Plan {
    cusparseHandle_t handle{};
    cusparseSpMatDescr_t a{};
    cusparseDnMatDescr_t b{}, c{};
    cusparseSpMMAlg_t algorithm{};
    void* workspace{};
    size_t bytes{};
    cudaDataType dtype{CUDA_R_32F};
    float alpha32{1}, beta32{0};
    double alpha64{1}, beta64{0};
    const void* alpha() const { return dtype == CUDA_R_64F ? static_cast<const void*>(&alpha64) : &alpha32; }
    const void* beta() const { return dtype == CUDA_R_64F ? static_cast<const void*>(&beta64) : &beta32; }
    ~Plan() {
        if (workspace) cudaFree(workspace);
        if (c) cusparseDestroyDnMat(c);
        if (b) cusparseDestroyDnMat(b);
        if (a) cusparseDestroySpMat(a);
        if (handle) cusparseDestroy(handle);
    }
};
static thread_local std::string error_message;

extern "C" const char* prepared_error() { return error_message.c_str(); }
extern "C" void prepared_free(Plan* p) { delete p; }
extern "C" size_t prepared_workspace(Plan* p) { return p->bytes; }

extern "C" Plan* prepared_create(int block, int algorithm, int wide, int64_t n, int64_t m,
                                 int64_t features, int64_t entries,
                                 void* ptr, void* indices, void* vals,
                                 void* x, void* out, cudaStream_t stream) {
    auto p = new Plan();
    p->dtype = wide ? CUDA_R_64F : CUDA_R_32F;
    auto ok = [&](cusparseStatus_t status) {
        if (status == CUSPARSE_STATUS_SUCCESS) return true;
        error_message = cusparseGetErrorString(status);
        return false;
    };
    p->algorithm = static_cast<cusparseSpMMAlg_t>(algorithm);
    if (!ok(cusparseCreate(&p->handle)) || !ok(cusparseSetStream(p->handle, stream))) {
        delete p;
        return nullptr;
    }
    auto status = block ? cusparseCreateBlockedEll(&p->a,n,m,block,entries,indices,vals,
                              CUSPARSE_INDEX_32I,CUSPARSE_INDEX_BASE_ZERO,p->dtype)
                        : cusparseCreateCsr(&p->a,n,m,entries,ptr,indices,vals,
                              CUSPARSE_INDEX_32I,CUSPARSE_INDEX_32I,CUSPARSE_INDEX_BASE_ZERO,p->dtype);
    if (!ok(status) ||
        !ok(cusparseCreateDnMat(&p->b,m,features,features,x,p->dtype,CUSPARSE_ORDER_ROW)) ||
        !ok(cusparseCreateDnMat(&p->c,n,features,features,out,p->dtype,CUSPARSE_ORDER_ROW)) ||
        !ok(cusparseSpMM_bufferSize(p->handle,CUSPARSE_OPERATION_NON_TRANSPOSE,CUSPARSE_OPERATION_NON_TRANSPOSE,
               p->alpha(),p->a,p->b,p->beta(),p->c,p->dtype,p->algorithm,&p->bytes))) {
        delete p;
        return nullptr;
    }
    if (p->bytes && cudaMalloc(&p->workspace,p->bytes) != cudaSuccess) {
        error_message = "workspace allocation failed";
        delete p;
        return nullptr;
    }
    if (!ok(cusparseSpMM_preprocess(p->handle,CUSPARSE_OPERATION_NON_TRANSPOSE,CUSPARSE_OPERATION_NON_TRANSPOSE,
                p->alpha(),p->a,p->b,p->beta(),p->c,p->dtype,p->algorithm,p->workspace))) {
        delete p;
        return nullptr;
    }
    return p;
}

extern "C" int prepared_run(Plan* p) {
    auto result = cusparseSpMM(p->handle,CUSPARSE_OPERATION_NON_TRANSPOSE,CUSPARSE_OPERATION_NON_TRANSPOSE,
                p->alpha(),p->a,p->b,p->beta(),p->c,p->dtype,p->algorithm,p->workspace);
    if (result != CUSPARSE_STATUS_SUCCESS) error_message = cusparseGetErrorString(result);
    return static_cast<int>(result);
}
