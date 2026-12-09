#include "glog/logging.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace infini_train::kernels::mlu {
namespace {
using TensorPtr = std::shared_ptr<Tensor>;
using Shape = std::vector<int64_t>;
constexpr auto kCpu = Device::DeviceType::kCPU;
TensorPtr On(const TensorPtr &x, Device d) { return std::make_shared<Tensor>(x->To(d)); }
TensorPtr Host(const TensorPtr &x) { return On(x, Device(kCpu, 0)); }
TensorPtr CastTo(const TensorPtr &x, DataType t) { return x->Dtype() == t ? x : std::make_shared<Tensor>(x->To(t)); }
TensorPtr GatherIndices(const TensorPtr &index, const Shape &dims, int64_t dim) {
    CHECK(index->Dtype() == DataType::kINT64);
    CHECK_EQ(index->Dims().size(), dims.size());
    if (dim < 0) {
        dim += static_cast<int64_t>(dims.size());
    }
    CHECK_GE(dim, 0);
    CHECK_LT(dim, static_cast<int64_t>(dims.size()));
    auto idx = Host(index);
    auto *ptr = static_cast<const int64_t *>(idx->DataPtr());
    for (std::size_t i = 0; i < idx->NumElements(); ++i) {
        CHECK_GE(ptr[i], 0);
        CHECK_LT(ptr[i], dims[dim]);
    }
    return idx;
}
TensorPtr HostFloat(const TensorPtr &x) {
    CHECK(x->Dtype() == DataType::kFLOAT32 || x->Dtype() == DataType::kBFLOAT16 || x->Dtype() == DataType::kFLOAT16);
    return Host(CastTo(x, DataType::kFLOAT32));
}
} // namespace
// Use the release's checked CPU routing kernels until native indexed copies are available.
TensorPtr ScatterForward(const TensorPtr &values, const TensorPtr &indices, const Shape &dims) {
    CHECK(values->GetDevice() == indices->GetDevice());
    CHECK(!dims.empty());
    auto shape = indices->Dims();
    CHECK_EQ(shape.size(), dims.size());
    shape.back() = dims.back();
    CHECK(shape == dims);
    auto x = Host(values), idx = Host(indices);
    auto y = Dispatcher::Instance()
                 .GetKernel({kCpu, "ScatterForward"})
                 .Call<TensorPtr, const TensorPtr &, const TensorPtr &, const Shape &>(x, idx, dims);
    return On(y, values->GetDevice());
}
TensorPtr ScatterBackward(const TensorPtr &g, const TensorPtr &indices) {
    CHECK(g->GetDevice() == indices->GetDevice());
    CHECK(!g->Dims().empty());
    auto shape = indices->Dims();
    CHECK_EQ(g->Dims().size(), shape.size());
    shape.back() = g->Dims().back();
    CHECK(shape == g->Dims());
    auto x = Host(g), idx = Host(indices);
    auto y = Dispatcher::Instance()
                 .GetKernel({kCpu, "ScatterBackward"})
                 .Call<TensorPtr, const TensorPtr &, const TensorPtr &>(x, idx);
    return On(y, g->GetDevice());
}
TensorPtr GatherForward(const TensorPtr &x, const TensorPtr &index, int64_t dim) {
    CHECK(x->GetDevice() == index->GetDevice());
    auto idx = GatherIndices(index, x->Dims(), dim), in = HostFloat(x);
    auto y = Dispatcher::Instance()
                 .GetKernel({kCpu, "GatherForward"})
                 .Call<TensorPtr, const TensorPtr &, const TensorPtr &, int64_t>(in, idx, dim);
    return CastTo(On(y, x->GetDevice()), x->Dtype());
}
TensorPtr GatherBackward(const TensorPtr &g, const TensorPtr &index, int64_t dim, const Shape &dims) {
    CHECK(g->GetDevice() == index->GetDevice());
    CHECK(g->Dims() == index->Dims());
    auto idx = GatherIndices(index, dims, dim), in = HostFloat(g);
    auto y = Dispatcher::Instance()
                 .GetKernel({kCpu, "GatherBackward"})
                 .Call<TensorPtr, const TensorPtr &, const TensorPtr &, int64_t, const Shape &>(in, idx, dim, dims);
    return CastTo(On(y, g->GetDevice()), g->Dtype());
}
} // namespace infini_train::kernels::mlu
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, ScatterForward,
                infini_train::kernels::mlu::ScatterForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, ScatterBackward,
                infini_train::kernels::mlu::ScatterBackward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, GatherForward,
                infini_train::kernels::mlu::GatherForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, GatherBackward,
                infini_train::kernels::mlu::GatherBackward)
