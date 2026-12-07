#include "runtime/ascend_workspace_arena.h"

#include <map>
#include <memory>
#include <mutex>
#include <utility>

#include "infini_train/include/core/runtime/device_guard.h"

#include "runtime/ascend_runtime.h"

namespace infini_train::core::ascend {
namespace {

struct Workspace {
    void *data = nullptr;
    size_t capacity = 0;
    std::shared_ptr<void> context;
};

using WorkspaceKey = std::pair<int8_t, aclrtStream>;

struct WorkspaceArenaState {
    std::mutex mutex;
    std::map<WorkspaceKey, Workspace> workspaces;
};

WorkspaceArenaState &GetWorkspaceArenaState() {
    // Intentionally leaked so static destruction cannot call ACL after
    // aclFinalize(). ReleaseAllWorkspaces performs the explicit cleanup.
    static auto *state = new WorkspaceArenaState();
    return *state;
}

} // namespace

void *AcquireWorkspace(Device device, Stream *stream, size_t size) {
    if (size == 0) {
        return nullptr;
    }

    auto acl_stream = GetAclStream(stream);
    const WorkspaceKey key(device.index(), acl_stream);
    auto &state = GetWorkspaceArenaState();
    std::lock_guard lock(state.mutex);
    auto &workspace = state.workspaces[key];

    if (workspace.data != nullptr && workspace.capacity >= size) {
        return workspace.data;
    }

    if (workspace.context == nullptr) {
        workspace.context = RetainAclContext(stream);
    }

    DeviceGuard device_guard(device);
    ScopedAclContext context_guard(workspace.context.get());

    auto *runtime = GetDeviceGuardImpl(device.type());

    if (workspace.data != nullptr) {
        // Workspace growth is infrequent. Drain this stream before returning the
        // old buffer to the pool so no queued ACLNN task can still use it.
        INFINI_ASCEND_CHECK(aclrtSynchronizeStream(acl_stream));
        runtime->Free(workspace.data);
        workspace.data = nullptr;
        workspace.capacity = 0;
    }

    void *new_data = nullptr;
    runtime->Malloc(&new_data, size);

    workspace.data = new_data;
    workspace.capacity = size;
    return workspace.data;
}

void ReleaseAllWorkspaces() {
    auto &state = GetWorkspaceArenaState();
    std::map<WorkspaceKey, Workspace> workspaces;
    {
        std::lock_guard lock(state.mutex);
        workspaces.swap(state.workspaces);
    }

    for (auto &[key, workspace] : workspaces) {
        if (workspace.context == nullptr) {
            continue;
        }

        const Device device(Device::DeviceType::kPrivateUse1, key.first);
        DeviceGuard device_guard(device);
        ScopedAclContext context_guard(workspace.context.get());
        INFINI_ASCEND_CHECK(aclrtSynchronizeDevice());

        auto *runtime = GetDeviceGuardImpl(device.type());
        if (workspace.data != nullptr) {
            runtime->Free(workspace.data);
        }
    }
}

} // namespace infini_train::core::ascend
