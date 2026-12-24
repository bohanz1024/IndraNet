// Lower one verified tensor instruction or one of its cotangents into the
// caller's existing Metal command sequence. The caller owns slots and hooks.
#pragma once

#include "backend/backend.h"
#include "model/transformer/binding.h"
#include "model/transformer/ops.h"

namespace tfi::detail {

GpuAct gpu_act(const std::string& act);

struct DeviceValue {
    Shape shape;
    int slot = -1;
    int64_t size() const { return shape_numel(shape); }
    bool supported() const;
    Tensor read(Gpu::Seq& seq) const;
};

struct TensorRecorder {
    const TransformerModel& m;
    Gpu::Seq& s;
    int& next;
    int meta;

    int allocate(int64_t count) const;
    void swap_axes(int x, int dst, int64_t a, int64_t b, int64_t d) const;
    void history(const RowBatch& rows, int prefix, const DeviceValue& x, const DeviceValue& out) const;
    void record(const ProgramValue& v, std::span<const DeviceValue> values, std::span<const int64_t> operands,
                const DeviceValue& out, const RowBatch& rows, int dst, int dy = -1, int arg = 0) const;
};

}  // namespace tfi::detail
