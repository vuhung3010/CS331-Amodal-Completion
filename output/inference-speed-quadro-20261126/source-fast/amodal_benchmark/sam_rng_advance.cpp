// Advance the pinned PyTorch CPU MT19937 without materializing discarded
// uniform weights. This changes no sampled value used by any model.
#include <ATen/CPUGeneratorImpl.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cstdint>
#include <mutex>

void advance_uniform_float32(uint64_t count) {
    auto generator = at::detail::getDefaultCPUGenerator();
    auto* implementation = generator.get<at::CPUGeneratorImpl>();
    std::lock_guard<std::mutex> lock(implementation->mutex_);
    auto engine = implementation->engine();
    while (count) {
        auto data = engine.data();
        // operator() predecrements left_. The last remaining slot triggers
        // next_state(), which must be executed by the original engine.
        const uint64_t available = data.left_ - 1;
        if (available) {
            const uint64_t take = std::min(available, count);
            data.left_ -= take;
            data.next_ += take;
            engine.set_data(data);
            count -= take;
        } else {
            engine();
            --count;
        }
    }
    implementation->set_engine(engine);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("advance_uniform_float32", &advance_uniform_float32);
}
