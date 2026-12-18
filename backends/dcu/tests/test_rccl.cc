#include <barrier>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/core/ccl/ccl.h"
#include "infini_train/include/core/ccl/ccl_common.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/process_group.h"
#include "infini_train/include/nn/parallel/reduce_op_type.h"
#include "infini_train/include/nn/parallel/work.h"
#include "infini_train/include/tensor.h"
#include "infini_train_dcu/backend.h"

namespace {
using namespace infini_train;
using core::CclComm;
using core::CclImpl;
using core::DeviceGuardImpl;
using nn::parallel::comm::ReduceOpType;
constexpr auto kBackend = Device::DeviceType::kPrivateUse1;
std::vector<int> RankIds(int nranks) {
    std::vector<int> ranks(nranks);
    std::iota(ranks.begin(), ranks.end(), 0);
    return ranks;
}

Device Dcu(int rank) { return Device(kBackend, rank); }

std::vector<float> Input(int rank, size_t n, int nranks, bool alltoall = false) {
    std::vector<float> values(nranks * n);
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = alltoall ? static_cast<float>(rank * 32 + (i / n) * 4 + (i % n) % 4)
                             : static_cast<float>(rank * 4 + i % 7);
    }
    return values;
}

std::vector<std::byte> Encode(const std::vector<float> &values, DataType dtype) {
    const auto width = kDataTypeToSize.at(dtype);
    std::vector<std::byte> bytes(values.size() * width);
    if (dtype == DataType::kFLOAT32) {
        std::memcpy(bytes.data(), values.data(), bytes.size());
    } else {
        for (size_t i = 0; i < values.size(); ++i) {
            const auto bits = static_cast<uint16_t>(std::bit_cast<uint32_t>(values[i]) >> 16);
            std::memcpy(bytes.data() + i * width, &bits, width);
        }
    }
    return bytes;
}

float Decode(const std::byte *bytes, DataType dtype) {
    if (dtype == DataType::kFLOAT32) {
        float value;
        std::memcpy(&value, bytes, sizeof(value));
        return value;
    }
    uint16_t bits;
    std::memcpy(&bits, bytes, sizeof(bits));
    return std::bit_cast<float>(static_cast<uint32_t>(bits) << 16);
}

enum class Op { kSum, kAvg, kBroadcast, kReduce, kAllGather, kReduceScatter, kAlltoAll, kSendRecv };

const char *Name(Op op) {
    switch (op) {
    case Op::kSum:
        return "allreduce_sum";
    case Op::kAvg:
        return "allreduce_avg";
    case Op::kBroadcast:
        return "broadcast_root1";
    case Op::kReduce:
        return "reduce_root1";
    case Op::kAllGather:
        return "allgather";
    case Op::kReduceScatter:
        return "reduce_scatter";
    case Op::kAlltoAll:
        return "alltoall";
    case Op::kSendRecv:
        return "send_recv";
    }
    return "unknown";
}

size_t OutputCount(Op op, size_t n, int nranks) { return op == Op::kAllGather || op == Op::kAlltoAll ? nranks * n : n; }

float Expected(Op op, int rank, size_t i, size_t n, int nranks) {
    switch (op) {
    case Op::kSum:
    case Op::kReduce:
        return static_cast<float>(2 * nranks * (nranks - 1) + nranks * (i % 7));
    case Op::kAvg:
        return static_cast<float>(2 * (nranks - 1) + i % 7);
    case Op::kBroadcast:
        return static_cast<float>(4 + i % 7);
    case Op::kAllGather:
        return static_cast<float>((i / n) * 4 + (i % n) % 7);
    case Op::kReduceScatter:
        return static_cast<float>(2 * nranks * (nranks - 1) + nranks * ((rank * n + i) % 7));
    case Op::kAlltoAll:
        return static_cast<float>((i / n) * 32 + rank * 4 + (i % n) % 4);
    case Op::kSendRecv:
        return static_cast<float>(((rank + nranks - 1) % nranks) * 4 + i % 7);
    }
    return -1;
}

struct Buffers {
    DeviceGuardImpl *runtime;
    int rank;
    void *source = nullptr;
    void *send = nullptr;
    void *recv = nullptr;
    core::Stream *compute = nullptr;
    core::Stream *comm = nullptr;
    core::Event *ready = nullptr;
    core::Event *done = nullptr;

    Buffers(DeviceGuardImpl *runtime, int rank, size_t bytes) : runtime(runtime), rank(rank) {
        runtime->SetDevice(Dcu(rank));
        runtime->Malloc(&source, bytes);
        runtime->Malloc(&send, bytes);
        runtime->Malloc(&recv, bytes);
        compute = runtime->GetStream(Dcu(rank));
        comm = runtime->CreateStream(Dcu(rank));
        runtime->EventCreateWithFlags(&ready, core::EventFlag::kDisableTiming);
        runtime->EventCreateWithFlags(&done, core::EventFlag::kDisableTiming);
    }

    ~Buffers() {
        runtime->SetDevice(Dcu(rank));
        runtime->SynchronizeStream(compute);
        runtime->SynchronizeStream(comm);
        runtime->EventDestroy(ready);
        runtime->EventDestroy(done);
        runtime->DestroyStream(comm);
        runtime->Free(source);
        runtime->Free(send);
        runtime->Free(recv);
    }
};

void DirectCase(CclImpl *ccl, DeviceGuardImpl *runtime, const std::vector<CclComm *> &comms, DataType dtype, size_t n,
                Op op) {
    const int nranks = static_cast<int>(comms.size());
    const size_t bytes = nranks * n * kDataTypeToSize.at(dtype);
    std::vector<std::unique_ptr<Buffers>> buffers(nranks);
    std::vector<std::vector<std::byte>> uploads(nranks);
    for (int rank = 0; rank < nranks; ++rank) {
        buffers[rank] = std::make_unique<Buffers>(runtime, rank, bytes);
        auto &b = *buffers[rank];
        uploads[rank] = Encode(Input(rank, n, nranks, op == Op::kAlltoAll), dtype);
        runtime->MemcpyAsync(b.source, uploads[rank].data(), bytes, core::MemcpyKind::kH2D, b.compute);

        runtime->MemcpyAsync(b.send, b.source, bytes, core::MemcpyKind::kD2D, b.compute);
        runtime->EventRecord(b.ready, b.compute);
        runtime->StreamWaitEvent(b.comm, b.ready, 0);
    }
    ccl->GroupStart();
    for (int rank = 0; rank < nranks; ++rank) {
        runtime->SetDevice(Dcu(rank));
        auto &b = *buffers[rank];
        switch (op) {
        case Op::kSum:
        case Op::kAvg:
            ccl->AllReduce(b.send, b.recv, n, dtype, op == Op::kSum ? ReduceOpType::kSum : ReduceOpType::kAvg,
                           comms[rank], b.comm);
            break;
        case Op::kBroadcast:
            ccl->Broadcast(b.send, b.recv, n, dtype, 1, comms[rank], b.comm);
            break;
        case Op::kReduce:
            ccl->Reduce(b.send, b.recv, n, dtype, ReduceOpType::kSum, 1, comms[rank], b.comm);
            break;
        case Op::kAllGather:
            ccl->AllGather(b.send, b.recv, n, dtype, comms[rank], b.comm);
            break;
        case Op::kReduceScatter:
            ccl->ReduceScatter(b.send, b.recv, n, dtype, ReduceOpType::kSum, comms[rank], b.comm);
            break;
        case Op::kAlltoAll:
            ccl->AlltoAll(b.send, b.recv, n, dtype, comms[rank], b.comm);
            break;
        case Op::kSendRecv:
            ccl->Send(b.send, n, dtype, (rank + 1) % nranks, comms[rank], b.comm);
            ccl->Recv(b.recv, n, dtype, (rank + nranks - 1) % nranks, comms[rank], b.comm);
            break;
        }
    }
    ccl->GroupEnd();
    for (int rank = 0; rank < nranks; ++rank) {
        runtime->SetDevice(Dcu(rank));
        auto &b = *buffers[rank];
        runtime->EventRecord(b.done, b.comm);
        runtime->StreamWaitEvent(b.compute, b.done, 0);
        std::vector<std::byte> result(bytes);
        runtime->MemcpyAsync(result.data(), b.recv, bytes, core::MemcpyKind::kD2H, b.compute);
        CHECK(runtime->EventQuery(b.done) == core::RuntimeStatus::kSuccess);
        core::CclStatus status;
        ccl->GetAsyncError(comms[rank], &status);
        CHECK(status == core::CclStatus::kSuccess);
        if (op == Op::kReduce && rank != 1) {
            continue;
        }
        for (size_t i = 0; i < OutputCount(op, n, nranks); ++i) {
            CHECK_EQ(Decode(result.data() + i * kDataTypeToSize.at(dtype), dtype), Expected(op, rank, i, n, nranks))
                << Name(op) << " rank=" << rank << " element=" << i << " n=" << n;
        }
    }
    std::cout << "PASS direct " << Name(op) << " dtype=" << (dtype == DataType::kFLOAT32 ? "fp32" : "bf16")
              << " count=" << n << std::endl;
}

size_t DirectSuite(CclImpl *ccl, DeviceGuardImpl *runtime, bool init_rank, int nranks) {
    std::vector<CclComm *> comms(nranks);
    if (init_rank) {
        core::CclUniqueId *id_raw = nullptr;
        ccl->GetUniqueId(&id_raw);
        std::unique_ptr<core::CclUniqueId> id(id_raw);
        std::vector<std::byte> serialized(id->Size());
        std::memcpy(serialized.data(), id->Data(), id->Size());
        id->Load(serialized.data(), serialized.size());
        ccl->GroupStart();
        for (int rank = 0; rank < nranks; ++rank) {
            runtime->SetDevice(Dcu(rank));
            ccl->CommInitRank(&comms[rank], nranks, *id, rank);
        }
        ccl->GroupEnd();
    } else {
        const auto devices = RankIds(nranks);
        ccl->CommInitAll(comms.data(), nranks, devices.data());
    }
    size_t cases = 0;
    for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
        for (size_t n : init_rank ? std::vector<size_t>{17} : std::vector<size_t>{1, 17, 65537}) {
            for (auto op : {Op::kSum, Op::kAvg, Op::kBroadcast, Op::kReduce, Op::kAllGather, Op::kReduceScatter,
                            Op::kAlltoAll, Op::kSendRecv}) {
                DirectCase(ccl, runtime, comms, dtype, n, op);
                ++cases;
            }
        }
    }
    for (int rank = 0; rank < nranks; ++rank) {
        runtime->SetDevice(Dcu(rank));
        ccl->CommDestroy(comms[rank]);
        delete comms[rank];
    }
    return cases;
}

std::shared_ptr<Tensor> DeviceValues(const std::vector<float> &values, DataType dtype, int rank) {
    Tensor host(values.data(), {static_cast<int64_t>(values.size())}, DataType::kFLOAT32, Device());
    auto tensor = std::make_shared<Tensor>(host.To(Dcu(rank)));
    return dtype == DataType::kFLOAT32 ? tensor : std::make_shared<Tensor>(tensor->To(dtype));
}

size_t ProcessGroupSuite(DeviceGuardImpl *runtime, int nranks) {
    nn::parallel::ProcessGroup pg(kBackend, "dcu-rccl-acceptance", RankIds(nranks));
    std::barrier ranks_ready(nranks);
    std::vector<std::thread> workers(nranks);
    for (int rank = 0; rank < nranks; ++rank) {
        workers[rank] = std::thread([&, rank] {
            runtime->SetDevice(Dcu(rank));
            constexpr size_t n = 257;
            for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
                for (auto op : {Op::kSum, Op::kAvg, Op::kBroadcast, Op::kAllGather, Op::kReduceScatter, Op::kAlltoAll,
                                Op::kSendRecv}) {
                    auto input_values = Input(rank, n, nranks, op == Op::kAlltoAll);
                    if (op != Op::kAlltoAll && op != Op::kReduceScatter) {
                        input_values.resize(n);
                    }
                    auto input = DeviceValues(input_values, dtype, rank);
                    auto output = std::make_shared<Tensor>(
                        std::vector<int64_t>{static_cast<int64_t>(OutputCount(op, n, nranks))}, dtype, Dcu(rank));
                    ranks_ready.arrive_and_wait();
                    std::shared_ptr<nn::parallel::Work> work;
                    switch (op) {
                    case Op::kSum:
                    case Op::kAvg:
                        output = input;
                        work = pg.AllReduce(input, op == Op::kSum ? ReduceOpType::kSum : ReduceOpType::kAvg, true);
                        break;
                    case Op::kBroadcast:
                        output = input;
                        work = pg.Broadcast({input}, 1, true);
                        break;
                    case Op::kAllGather:
                        work = pg.AllGather(output, input, true);
                        break;
                    case Op::kReduceScatter:
                        work = pg.ReduceScatter(output, input, ReduceOpType::kSum, true);
                        break;
                    case Op::kAlltoAll:
                        work = pg.AlltoAll(output, input, true);
                        break;
                    case Op::kSendRecv:
                        work
                            = pg.BatchSendRecv({{nn::parallel::P2POpType::kSend, input, (rank + 1) % nranks},
                                                {nn::parallel::P2POpType::kRecv, output, (rank + nranks - 1) % nranks}},
                                               true);
                        break;
                    case Op::kReduce:
                        LOG(FATAL) << "Reduce is tested directly";
                        break;
                    }
                    CHECK(work);
                    CHECK(work->WaitNonBlocking());

                    auto fp32 = output->To(DataType::kFLOAT32);
                    auto host = fp32.To(Device());
                    const auto *values = static_cast<const float *>(host.DataPtr());
                    for (size_t i = 0; i < OutputCount(op, n, nranks); ++i) {
                        CHECK_EQ(values[i], Expected(op, rank, i, n, nranks))
                            << Name(op) << " rank=" << rank << " i=" << i;
                    }
                    CHECK(work->WaitBlocking(std::chrono::seconds(30)));
                    CHECK(work->IsCompleted());
                    CHECK(work->IsSuccess());
                    ranks_ready.arrive_and_wait();
                    if (rank == 0) {
                        std::cout << "PASS process_group_async " << Name(op)
                                  << " dtype=" << (dtype == DataType::kFLOAT32 ? "fp32" : "bf16") << std::endl;
                    }
                }
            }
        });
    }
    for (auto &worker : workers) { worker.join(); }
    return 14;
}

size_t MultiProcessGroupSuite(DeviceGuardImpl *runtime, int nranks) {
    const int rank = nn::parallel::global::GetGlobalProcRank();
    const int device_index = nn::parallel::global::GetDeviceIndex(0);
    CHECK_EQ(nn::parallel::global::GetNnodes(), 1);
    CHECK_EQ(nn::parallel::global::GetNprocPerNode(), nranks);
    CHECK_EQ(nn::parallel::global::GetWorldSize(), nranks);
    CHECK_EQ(nn::parallel::global::GetNthreadPerProc(), 1);
    CHECK_EQ(rank, nn::parallel::global::GetLocalProcRank());
    CHECK(std::getenv("INFINI_RUN_ID") != nullptr) << "Use the multiprocess test launcher for a unique rendezvous ID";
    nn::parallel::global::thread_global_rank = rank;
    runtime->SetDevice(Dcu(device_index));

    nn::parallel::ProcessGroup pg(kBackend, "dcu-rccl-multiprocess-acceptance", RankIds(nranks));
    size_t cases = 0;
    for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
        for (size_t n : {size_t{1}, size_t{17}, size_t{65537}}) {
            for (auto op : {Op::kSum, Op::kAvg, Op::kBroadcast, Op::kAllGather, Op::kReduceScatter, Op::kAlltoAll,
                            Op::kSendRecv}) {
                auto input_values = Input(rank, n, nranks, op == Op::kAlltoAll);
                if (op != Op::kAlltoAll && op != Op::kReduceScatter) {
                    input_values.resize(n);
                }
                auto input = DeviceValues(input_values, dtype, device_index);
                auto output = std::make_shared<Tensor>(
                    std::vector<int64_t>{static_cast<int64_t>(OutputCount(op, n, nranks))}, dtype, Dcu(device_index));
                std::shared_ptr<nn::parallel::Work> work;
                switch (op) {
                case Op::kSum:
                case Op::kAvg:
                    output = input;
                    work = pg.AllReduce(input, op == Op::kSum ? ReduceOpType::kSum : ReduceOpType::kAvg, true);
                    break;
                case Op::kBroadcast:
                    output = input;
                    work = pg.Broadcast({input}, 1, true);
                    break;
                case Op::kAllGather:
                    work = pg.AllGather(output, input, true);
                    break;
                case Op::kReduceScatter:
                    work = pg.ReduceScatter(output, input, ReduceOpType::kSum, true);
                    break;
                case Op::kAlltoAll:
                    work = pg.AlltoAll(output, input, true);
                    break;
                case Op::kSendRecv:
                    work = pg.BatchSendRecv({{nn::parallel::P2POpType::kSend, input, (rank + 1) % nranks},
                                             {nn::parallel::P2POpType::kRecv, output, (rank + nranks - 1) % nranks}},
                                            true);
                    break;
                case Op::kReduce:
                    LOG(FATAL) << "Reduce is tested directly";
                    break;
                }
                CHECK(work);
                CHECK(work->WaitNonBlocking());

                auto fp32 = output->To(DataType::kFLOAT32);
                auto host = fp32.To(Device());
                const auto *values = static_cast<const float *>(host.DataPtr());
                for (size_t i = 0; i < OutputCount(op, n, nranks); ++i) {
                    CHECK_EQ(values[i], Expected(op, rank, i, n, nranks))
                        << "multiprocess " << Name(op) << " rank=" << rank << " i=" << i << " n=" << n;
                }
                CHECK(work->WaitBlocking(std::chrono::seconds(30)));
                CHECK(work->IsCompleted());
                CHECK(work->IsSuccess());
                ++cases;
                std::cout << "PASS multiprocess_async " << Name(op) << " rank=" << rank
                          << " dtype=" << (dtype == DataType::kFLOAT32 ? "fp32" : "bf16") << " count=" << n
                          << std::endl;
            }
        }
    }
    return cases;
}
}

int main(int argc, char **argv) {
    google::InitGoogleLogging(argv[0]);
    infini_train::dcu::RegisterBackend();
    auto *runtime = core::GetDeviceGuardImpl(kBackend);
    const char *world_size = std::getenv("WORLD_SIZE");
    const char *configured = std::getenv("DCU_TEST_RANKS");
    const std::string size
        = configured ? configured : (world_size && std::string(world_size) != "1" ? world_size : "2");
    CHECK(size == "2" || size == "8") << "DCU_TEST_RANKS must be 2 or 8";
    const int nranks = std::stoi(size);
    CHECK_GE(runtime->DeviceCount(), nranks) << "Insufficient visible DCUs for " << nranks << " ranks";
    const bool multiprocess
        = (argc == 2 && std::string(argv[1]) == "--multiprocess") || (world_size && std::string(world_size) != "1");
    if (multiprocess) {
        nn::parallel::global::InitAllEnv(1, 1, false, 1, 1, 1, std::nullopt);
        const size_t cases = MultiProcessGroupSuite(runtime, nranks);
        std::cout << "{\"passed\":true,\"devices\":" << nranks << ",\"processes\":" << nranks
                  << ",\"rank\":" << nn::parallel::global::GetGlobalProcRank()
                  << ",\"process_group_async_cases\":" << cases << "}" << std::endl;
        return 0;
    }
    nn::parallel::global::InitAllEnv(nranks, 1, false, 1, 1, 1, std::nullopt);
    auto *ccl = core::GetCclImpl(kBackend);
    const size_t direct_cases = DirectSuite(ccl, runtime, false, nranks) + DirectSuite(ccl, runtime, true, nranks);
    const size_t process_group_cases = ProcessGroupSuite(runtime, nranks);
    std::cout << "{\"passed\":true,\"devices\":" << nranks << ",\"direct_collective_cases\":" << direct_cases
              << ",\"process_group_async_cases\":" << process_group_cases << "}" << std::endl;
    return 0;
}
