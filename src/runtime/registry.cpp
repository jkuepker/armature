// src/runtime/registry.cpp — String-keyed open ModelRegistry (zero closed enums).

#include "armature/registry.hpp"

#include <algorithm>
#include <mutex>
#include <string>
#include <vector>

namespace armature {

struct ModelRegistry::Impl {
    mutable std::mutex                             mu;
    std::vector<std::shared_ptr<const ModelBackend>> backends;
};

ModelRegistry::ModelRegistry() : impl_(std::make_unique<Impl>()) {}

ModelRegistry& ModelRegistry::instance() {
    static ModelRegistry reg;
    return reg;
}

void ModelRegistry::register_backend(std::shared_ptr<const ModelBackend> backend) {
    if (!backend) return;
    const std::string fam = backend->family_name();
    const std::string bname = backend->backend_name();
    std::lock_guard<std::mutex> lk(impl_->mu);
    for (auto& existing : impl_->backends) {
        if (existing->family_name() == fam && existing->backend_name() == bname) {
            existing = std::move(backend);
            return;
        }
    }
    impl_->backends.push_back(std::move(backend));
}

Status ModelRegistry::resolve(std::string_view family_hint,
                              std::string_view model_path,
                              std::shared_ptr<const ModelBackend>* out) const {
    if (!out) {
        return Status::Err(ErrorCode::InvalidArgument, "ModelRegistry::resolve out is null");
    }
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!family_hint.empty()) {
        for (const auto& b : impl_->backends) {
            if (b->family_name() == family_hint) {
                *out = b;
                return Status::Ok();
            }
        }
        return Status::Err(ErrorCode::Unsupported,
                           "ModelRegistry: no backend registered for family '" + std::string(family_hint) + "'");
    }
    for (const auto& b : impl_->backends) {
        if (b->can_load(model_path)) {
            *out = b;
            return Status::Ok();
        }
    }
    return Status::Err(ErrorCode::Unsupported,
                       "ModelRegistry: no registered backend recognized model path '" + std::string(model_path) + "'");
}

std::vector<std::string> ModelRegistry::registered_families() const {
    std::vector<std::string> out;
    std::lock_guard<std::mutex> lk(impl_->mu);
    for (const auto& b : impl_->backends) {
        const std::string f = b->family_name();
        if (std::find(out.begin(), out.end(), f) == out.end()) {
            out.push_back(f);
        }
    }
    return out;
}

void ModelRegistry::clear() {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->backends.clear();
}

} // namespace armature
