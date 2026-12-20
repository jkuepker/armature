// src/cache/radix_tree.cpp — Thread-safe logical prefix RadixTree with LRU leaf eviction.

#include "armature/cache.hpp"

#include <cstring>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace armature::cache {

namespace {

struct Hash256KeyHash {
    size_t operator()(const Hash256& h) const noexcept {
        uint64_t v = 0;
        std::memcpy(&v, h.data(), sizeof(v));
        return static_cast<size_t>(v);
    }
};

struct RadixNode {
    Hash256  key{};
    Hash256  parent_key{};
    int32_t  page_id   = -1;
    uint32_t ref_count = 0;
    uint64_t last_used = 0;
    std::vector<Hash256> children;
};

} // namespace

struct RadixTree::Impl {
    uint32_t                                        page_tokens = kDefaultGlobalPageTokens;
    mutable std::mutex                              mu;
    uint64_t                                        clock       = 0;
    std::unordered_map<Hash256, RadixNode, Hash256KeyHash> nodes;
    std::unordered_map<int32_t, Hash256>            page_to_key;
};

RadixTree::RadixTree(uint32_t page_tokens) : impl_(std::make_unique<Impl>()) {
    impl_->page_tokens = page_tokens > 0 ? page_tokens : kDefaultGlobalPageTokens;
}

RadixTree::~RadixTree() = default;

RadixTree::LookupResult RadixTree::match_prefix(const int32_t* tokens, size_t count) const {
    LookupResult res;
    if (!tokens || count < impl_->page_tokens) return res;

    std::lock_guard<std::mutex> lk(impl_->mu);
    const size_t full_pages = count / impl_->page_tokens;
    Hash256 parent{};
    for (size_t p = 0; p < full_pages; ++p) {
        const Hash256 key = hash_prefix_page(
            parent, tokens + p * impl_->page_tokens, impl_->page_tokens);
        auto it = impl_->nodes.find(key);
        if (it == impl_->nodes.end()) break;
        it->second.last_used = ++impl_->clock;
        res.matched_pages++;
        res.page_ids.push_back(it->second.page_id);
        res.page_hashes.push_back(key);
        res.last_page_hash = key;
        parent = key;
    }
    return res;
}

void RadixTree::insert_pages(const int32_t* tokens,
                             size_t count,
                             const std::vector<int32_t>& page_ids) {
    if (!tokens || count < impl_->page_tokens || page_ids.empty()) return;

    std::lock_guard<std::mutex> lk(impl_->mu);
    const size_t full_pages = std::min(count / impl_->page_tokens, page_ids.size());
    Hash256 parent{};
    for (size_t p = 0; p < full_pages; ++p) {
        const Hash256 key = hash_prefix_page(
            parent, tokens + p * impl_->page_tokens, impl_->page_tokens);
        auto it = impl_->nodes.find(key);
        if (it != impl_->nodes.end()) {
            it->second.last_used = ++impl_->clock;
        } else {
            RadixNode node;
            node.key        = key;
            node.parent_key = parent;
            node.page_id    = page_ids[p];
            node.last_used  = ++impl_->clock;
            impl_->nodes.emplace(key, std::move(node));
            impl_->page_to_key[page_ids[p]] = key;
            if (p > 0) {
                auto pit = impl_->nodes.find(parent);
                if (pit != impl_->nodes.end()) {
                    pit->second.children.push_back(key);
                }
            }
        }
        parent = key;
    }
}

int32_t RadixTree::evict_lru_page() {
    std::lock_guard<std::mutex> lk(impl_->mu);
    Hash256 best_key{};
    uint64_t best_ts = std::numeric_limits<uint64_t>::max();
    bool found = false;

    for (const auto& [key, node] : impl_->nodes) {
        if (node.ref_count == 0 && node.children.empty() && node.last_used < best_ts) {
            best_ts = node.last_used;
            best_key = key;
            found = true;
        }
    }
    if (!found) return -1;

    auto it = impl_->nodes.find(best_key);
    const int32_t evicted_page = it->second.page_id;
    const Hash256 parent_key = it->second.parent_key;
    impl_->nodes.erase(it);
    impl_->page_to_key.erase(evicted_page);

    auto pit = impl_->nodes.find(parent_key);
    if (pit != impl_->nodes.end()) {
        auto& ch = pit->second.children;
        for (size_t i = 0; i < ch.size(); ++i) {
            if (ch[i] == best_key) {
                ch[i] = ch.back();
                ch.pop_back();
                break;
            }
        }
    }
    return evicted_page;
}

void RadixTree::pin_pages(const std::vector<int32_t>& page_ids) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    for (int32_t pid : page_ids) {
        auto kit = impl_->page_to_key.find(pid);
        if (kit == impl_->page_to_key.end()) continue;
        auto nit = impl_->nodes.find(kit->second);
        if (nit != impl_->nodes.end()) {
            nit->second.ref_count++;
            nit->second.last_used = ++impl_->clock;
        }
    }
}

void RadixTree::unpin_pages(const std::vector<int32_t>& page_ids) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    for (int32_t pid : page_ids) {
        auto kit = impl_->page_to_key.find(pid);
        if (kit == impl_->page_to_key.end()) continue;
        auto nit = impl_->nodes.find(kit->second);
        if (nit != impl_->nodes.end() && nit->second.ref_count > 0) {
            nit->second.ref_count--;
        }
    }
}

size_t RadixTree::node_count() const noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->nodes.size();
}

void RadixTree::clear() {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->nodes.clear();
    impl_->page_to_key.clear();
    impl_->clock = 0;
}

} // namespace armature::cache
