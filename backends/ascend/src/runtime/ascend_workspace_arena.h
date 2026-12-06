#pragma once

#include <cstddef>

#include "acl/acl.h"

#include "infini_train/include/device.h"

namespace infini_train {
class Stream;
}

namespace infini_train::core::ascend {

// Returns a per-device, per-stream workspace buffer that remains alive until
// backend shutdown. Reusing the same buffer is safe inside one stream because
// ACLNN launches submitted to that stream execute in order.
void *AcquireWorkspace(Device device, Stream *stream, size_t size);

// Synchronizes ACL work and releases all cached workspace buffers. This must run
// before the backend releases its ACL runtime and contexts.
void ReleaseAllWorkspaces();

} // namespace infini_train::core::ascend
