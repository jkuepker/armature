// src/cache/radix_tree.cpp — Thread-safe logical prefix RadixTree with LRU leaf eviction.

#include "armature/cache.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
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

// =====================================================================================================
// RadixPrefixTree — production two-tier content-addressed prefix tree
// =====================================================================================================

std::vector<uint32_t> find_snapshot_boundaries(const int32_t* token_ids,
                                               uint32_t num_tokens,
                                               const ResumePolicy& policy) {
    std::vector<uint32_t> out;
    if (token_ids == nullptr || num_tokens == 0 || !policy.is_boundary) return out;
    for (uint32_t i = 0; i < num_tokens; ++i) {
        if (policy.is_boundary(token_ids[i])) {
            const uint32_t b = policy.floor_to_grid(i + 1u);
            if (b > 0 && (out.empty() || out.back() != b)) out.push_back(b);
        }
    }
    return out;
}

struct RadixPrefixTree::Impl {
    struct PageNode {
        Hash256              page_hash{};
        Hash256              parent_hash{};
        std::vector<int32_t> tokens;
        int32_t              ram_page_id = -1;
        bool                 on_ssd      = false;
        uint32_t             ref_count   = 0;
        uint64_t             last_tick   = 0;
    };
    struct LeafEntry {
        Hash256               entry_hash{};
        uint32_t              prompt_len = 0;
        std::vector<int32_t>  prefix_tokens;
        std::shared_ptr<void> ram_snap;
        uint64_t              ram_bytes = 0;
        bool                  on_ssd    = false;
        uint64_t              last_tick = 0;
    };

    Hash256  build_fp{};
    uint32_t page_tokens = kDefaultGlobalPageTokens;
    uint64_t max_ram_snapshot_bytes     = 0;
    uint64_t current_ram_snapshot_bytes = 0;

    mutable std::mutex mu;
    mutable uint64_t   tick = 0;
    std::unordered_map<Hash256, PageNode, Hash256KeyHash>                page_nodes;
    std::unordered_map<Hash256, LeafEntry, Hash256KeyHash>               leaves;
    std::unordered_map<uint32_t, std::vector<Hash256>>                   leaves_by_len;

    mutable std::atomic<uint64_t> hits{0};
    mutable std::atomic<uint64_t> queries{0};

    void erase_leaf_locked(const Hash256& eh) {
        auto it = leaves.find(eh);
        if (it == leaves.end()) return;
        auto lit = leaves_by_len.find(it->second.prompt_len);
        if (lit != leaves_by_len.end()) {
            auto& vec = lit->second;
            vec.erase(std::remove(vec.begin(), vec.end(), eh), vec.end());
            if (vec.empty()) leaves_by_len.erase(lit);
        }
        leaves.erase(it);
    }

    void drop_ram_locked(LeafEntry& le) {
        current_ram_snapshot_bytes = (current_ram_snapshot_bytes >= le.ram_bytes)
                                         ? (current_ram_snapshot_bytes - le.ram_bytes)
                                         : 0ULL;
        le.ram_snap.reset();
        le.ram_bytes = 0;
    }

    // Evict LRU RAM snapshots until `incoming` more bytes fit. SSD-resident leaves keep their index entry.
    void evict_to_budget_locked(uint64_t incoming) {
        if (max_ram_snapshot_bytes == 0) return;
        while (incoming > max_ram_snapshot_bytes ||
               current_ram_snapshot_bytes > max_ram_snapshot_bytes - incoming) {
            const Hash256* victim_key = nullptr;
            uint64_t oldest = std::numeric_limits<uint64_t>::max();
            for (const auto& kv : leaves) {
                if (kv.second.ram_snap != nullptr && kv.second.last_tick < oldest) {
                    oldest     = kv.second.last_tick;
                    victim_key = &kv.first;
                }
            }
            if (victim_key == nullptr) break;
            const Hash256 key = *victim_key; // copy: erase_leaf_locked invalidates the pointer
            LeafEntry& le = leaves.find(key)->second;
            drop_ram_locked(le);
            if (!le.on_ssd) erase_leaf_locked(key);
        }
    }
};

RadixPrefixTree::RadixPrefixTree(const Hash256& build_fp, uint32_t page_tokens, uint64_t max_ram_snapshot_bytes)
    : impl_(std::make_unique<Impl>()) {
    impl_->build_fp = build_fp;
    impl_->page_tokens = page_tokens > 0 ? page_tokens : kDefaultGlobalPageTokens;
    impl_->max_ram_snapshot_bytes = max_ram_snapshot_bytes;
}

RadixPrefixTree::~RadixPrefixTree() = default;

void RadixPrefixTree::insert_pages(const int32_t* token_ids,
                                   uint32_t num_pages,
                                   const int32_t* physical_page_ids,
                                   bool on_ssd,
                                   std::vector<Hash256>* out_page_hashes) {
    if (out_page_hashes) out_page_hashes->clear();
    if (token_ids == nullptr || num_pages == 0) return;
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (out_page_hashes) out_page_hashes->reserve(num_pages);

    const uint32_t pt = impl_->page_tokens;
    Hash256 parent = impl_->build_fp;
    for (uint32_t i = 0; i < num_pages; ++i) {
        const int32_t* blk = token_ids + static_cast<size_t>(i) * pt;
        const Hash256 key = hash_prefix_page(parent, blk, pt);
        auto it = impl_->page_nodes.find(key);
        if (it == impl_->page_nodes.end()) {
            Impl::PageNode node;
            node.page_hash   = key;
            node.parent_hash = parent;
            node.tokens.assign(blk, blk + pt);
            node.ram_page_id = (physical_page_ids != nullptr) ? physical_page_ids[i] : -1;
            if (node.ram_page_id < 0) node.ram_page_id = -1;
            node.on_ssd      = on_ssd;
            node.last_tick   = ++impl_->tick;
            impl_->page_nodes.emplace(key, std::move(node));
        } else {
            if (physical_page_ids != nullptr && physical_page_ids[i] >= 0) {
                it->second.ram_page_id = physical_page_ids[i];
            }
            if (on_ssd) it->second.on_ssd = true;
            it->second.last_tick = ++impl_->tick;
        }
        if (out_page_hashes) out_page_hashes->push_back(key);
        parent = key;
    }
}

void RadixPrefixTree::evict_ram_snapshots_for_incoming(uint64_t incoming_bytes) {
    if (incoming_bytes == 0) return;
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->evict_to_budget_locked(incoming_bytes);
}

void RadixPrefixTree::insert_leaf_snapshot(const int32_t* token_ids,
                                           uint32_t prompt_len,
                                           std::shared_ptr<void> ram_snap,
                                           uint64_t ram_bytes,
                                           bool on_ssd) {
    if (token_ids == nullptr || prompt_len == 0) return;
    if (ram_snap == nullptr) ram_bytes = 0;
    if (ram_bytes == 0) ram_snap.reset(); // a RAM payload without a charge is not a RAM payload

    std::lock_guard<std::mutex> lk(impl_->mu);
    const Hash256 eh = hash_leaf_entry(impl_->build_fp, token_ids, prompt_len);

    auto it = impl_->leaves.find(eh);
    if (it != impl_->leaves.end()) {
        // Replace the previous RAM payload first so the budget eviction below never picks this entry.
        if (ram_snap != nullptr) impl_->drop_ram_locked(it->second);
        if (ram_snap != nullptr) {
            impl_->evict_to_budget_locked(ram_bytes);
            it = impl_->leaves.find(eh); // evict_to_budget_locked never erases an entry without RAM, but re-find
            it->second.ram_snap  = std::move(ram_snap);
            it->second.ram_bytes = ram_bytes;
            impl_->current_ram_snapshot_bytes += ram_bytes;
        }
        if (on_ssd) it->second.on_ssd = true;
        it->second.last_tick = ++impl_->tick;
        if (it->second.ram_snap == nullptr && !it->second.on_ssd) impl_->erase_leaf_locked(eh);
        return;
    }

    if (ram_snap == nullptr && !on_ssd) return; // nothing to index

    if (ram_snap != nullptr) impl_->evict_to_budget_locked(ram_bytes);
    Impl::LeafEntry le;
    le.entry_hash = eh;
    le.prompt_len = prompt_len;
    le.prefix_tokens.assign(token_ids, token_ids + prompt_len);
    le.ram_snap   = std::move(ram_snap);
    le.ram_bytes  = le.ram_snap ? ram_bytes : 0;
    le.on_ssd     = on_ssd;
    le.last_tick  = ++impl_->tick;
    impl_->current_ram_snapshot_bytes += le.ram_bytes;
    impl_->leaves.emplace(eh, std::move(le));
    impl_->leaves_by_len[prompt_len].push_back(eh);
}

std::shared_ptr<void> RadixPrefixTree::get_ram_leaf_snapshot(const Hash256& entry_hash) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto it = impl_->leaves.find(entry_hash);
    if (it == impl_->leaves.end()) return nullptr;
    it->second.last_tick = ++impl_->tick;
    return it->second.ram_snap;
}

void RadixPrefixTree::mark_page_evicted_from_ram(const Hash256& page_hash) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto it = impl_->page_nodes.find(page_hash);
    if (it != impl_->page_nodes.end()) it->second.ram_page_id = -1;
}

void RadixPrefixTree::mark_page_in_ram(const Hash256& page_hash, int32_t physical_page_id) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto it = impl_->page_nodes.find(page_hash);
    if (it != impl_->page_nodes.end()) {
        it->second.ram_page_id = physical_page_id >= 0 ? physical_page_id : -1;
        it->second.last_tick   = ++impl_->tick;
    }
}

void RadixPrefixTree::mark_page_on_ssd(const Hash256& page_hash) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto it = impl_->page_nodes.find(page_hash);
    if (it != impl_->page_nodes.end()) it->second.on_ssd = true;
}

void RadixPrefixTree::mark_leaf_on_ssd(const Hash256& entry_hash) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto it = impl_->leaves.find(entry_hash);
    if (it != impl_->leaves.end()) it->second.on_ssd = true;
}

void RadixPrefixTree::add_page_ref(const Hash256& page_hash) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto it = impl_->page_nodes.find(page_hash);
    if (it != impl_->page_nodes.end()) {
        it->second.ref_count += 1;
        it->second.last_tick = ++impl_->tick;
    }
}

void RadixPrefixTree::release_page_ref(const Hash256& page_hash) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto it = impl_->page_nodes.find(page_hash);
    if (it != impl_->page_nodes.end() && it->second.ref_count > 0) it->second.ref_count -= 1;
}

bool RadixPrefixTree::select_evictable_ram_page(Hash256* out_page_hash, int32_t* out_physical_page_id) const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    uint64_t oldest = std::numeric_limits<uint64_t>::max();
    const Impl::PageNode* victim = nullptr;
    for (const auto& kv : impl_->page_nodes) {
        const Impl::PageNode& n = kv.second;
        if (n.ram_page_id >= 0 && n.ref_count == 0 && n.last_tick < oldest) {
            oldest = n.last_tick;
            victim = &n;
        }
    }
    if (victim == nullptr) return false;
    if (out_page_hash) *out_page_hash = victim->page_hash;
    if (out_physical_page_id) *out_physical_page_id = victim->ram_page_id;
    return true;
}

RadixLookupResult RadixPrefixTree::lookup(const int32_t* token_ids,
                                          uint32_t num_tokens,
                                          const SsdStore* ssd,
                                          bool require_snapshot,
                                          const ResumePolicy& policy) const {
    impl_->queries.fetch_add(1, std::memory_order_relaxed);
    RadixLookupResult res{};
    if (token_ids == nullptr || num_tokens == 0 || num_tokens <= policy.min_pass_rows) return res;

    std::lock_guard<std::mutex> lk(impl_->mu);
    const uint32_t pt = impl_->page_tokens;
    const bool ssd_on = (ssd != nullptr && ssd->is_open());

    // 1. Walk chained full-attention pages.
    const uint32_t max_full_pages = num_tokens / pt;
    Hash256 parent = impl_->build_fp;
    bool all_in_ram = true, any_ram = false, any_ssd = false;
    for (uint32_t i = 0; i < max_full_pages; ++i) {
        const int32_t* blk = token_ids + static_cast<size_t>(i) * pt;
        const Hash256 ph = hash_prefix_page(parent, blk, pt);

        int32_t ram_pid   = -1;
        bool    avail_ssd = false;
        auto it = impl_->page_nodes.find(ph);
        if (it != impl_->page_nodes.end() && it->second.tokens.size() == pt &&
            std::memcmp(it->second.tokens.data(), blk, static_cast<size_t>(pt) * sizeof(int32_t)) == 0) {
            ram_pid   = it->second.ram_page_id;
            avail_ssd = it->second.on_ssd;
            it->second.last_tick = ++impl_->tick;
        }
        if (ram_pid < 0 && !avail_ssd && ssd_on) avail_ssd = ssd->has_page(ph);
        if (ram_pid < 0 && !avail_ssd) break;

        if (ram_pid >= 0) {
            any_ram = true;
        } else {
            all_in_ram = false;
            any_ssd    = true;
        }
        res.page_hashes.push_back(ph);
        res.ram_page_ids.push_back(ram_pid);
        res.matched_full_pages += 1;
        parent = ph;
    }

    // 2. Longest leaf snapshot whose covering pages are all available.
    const uint64_t max_covered_len = static_cast<uint64_t>(res.matched_full_pages) * pt + (pt - 1u);
    auto usable_len = [&](uint32_t slen) noexcept {
        return slen > 0 && slen <= num_tokens && slen <= max_covered_len &&
               (slen / pt) <= res.matched_full_pages && policy.floor_to_grid(slen) == slen;
    };

    std::vector<uint32_t> cands;
    cands.reserve(impl_->leaves_by_len.size() + 8);
    for (const auto& kv : impl_->leaves_by_len) {
        if (usable_len(kv.first)) cands.push_back(kv.first);
    }
    if (ssd_on) {
        for (uint32_t slen : ssd->tail_prompt_lengths()) {
            if (usable_len(slen)) cands.push_back(slen);
        }
    }
    if (usable_len(policy.floor_to_grid(num_tokens))) cands.push_back(policy.floor_to_grid(num_tokens));
    for (uint32_t tb : find_snapshot_boundaries(token_ids, num_tokens, policy)) {
        if (usable_len(tb)) cands.push_back(tb);
    }
    std::sort(cands.begin(), cands.end(), std::greater<uint32_t>());
    cands.erase(std::unique(cands.begin(), cands.end()), cands.end());

    for (uint32_t slen : cands) {
        const Hash256 eh = hash_leaf_entry(impl_->build_fp, token_ids, slen);
        bool in_ram = false, on_ssd = false;
        auto lit = impl_->leaves.find(eh);
        if (lit != impl_->leaves.end() && lit->second.prefix_tokens.size() == slen &&
            std::memcmp(lit->second.prefix_tokens.data(), token_ids,
                        static_cast<size_t>(slen) * sizeof(int32_t)) == 0) {
            in_ram = (lit->second.ram_snap != nullptr);
            on_ssd = lit->second.on_ssd;
            lit->second.last_tick = ++impl_->tick;
        }
        if (!in_ram && !on_ssd && ssd_on) on_ssd = ssd->has_leaf_snapshot(eh);
        if (!in_ram && !on_ssd) continue;

        const uint32_t aligned = align_resume_len_bitwise(num_tokens, slen, slen,
                                                          policy.max_backoff, policy.min_pass_rows);
        if (aligned == 0) continue;
        res.raw_matched_tokens = slen;
        res.effective_resume   = aligned;
        res.snapshot_len       = slen;
        res.has_leaf_snapshot  = true;
        res.leaf_in_ram        = in_ram;
        res.leaf_on_ssd        = on_ssd;
        res.leaf_entry_hash    = eh;
        res.all_pages_in_ram   = all_in_ram && in_ram;
        res.any_from_ram       = any_ram || in_ram;
        res.any_from_ssd       = any_ssd || (!in_ram && on_ssd);
        impl_->hits.fetch_add(1, std::memory_order_relaxed);
        return res;
    }

    // 3. Page-only fallback when no recurrent/ring snapshot is required.
    if (!require_snapshot && res.matched_full_pages > 0) {
        const uint32_t raw_toks = res.matched_full_pages * pt;
        const uint32_t aligned  = policy.floor_to_grid(
            align_resume_len_bitwise(num_tokens, raw_toks, 0, policy.max_backoff, policy.min_pass_rows));
        if (aligned > 0) {
            res.raw_matched_tokens = raw_toks;
            res.effective_resume   = aligned;
            res.all_pages_in_ram   = all_in_ram;
            res.any_from_ram       = any_ram;
            res.any_from_ssd       = any_ssd;
            impl_->hits.fetch_add(1, std::memory_order_relaxed);
            return res;
        }
    }
    return RadixLookupResult{};
}

uint64_t RadixPrefixTree::ram_snapshot_bytes_used() const noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->current_ram_snapshot_bytes;
}

uint32_t RadixPrefixTree::cached_ram_pages_count() const noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    uint32_t cnt = 0;
    for (const auto& kv : impl_->page_nodes) {
        if (kv.second.ram_page_id >= 0) ++cnt;
    }
    return cnt;
}

size_t RadixPrefixTree::page_node_count() const noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->page_nodes.size();
}

size_t RadixPrefixTree::leaf_count() const noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->leaves.size();
}

uint64_t RadixPrefixTree::hits_total() const noexcept { return impl_->hits.load(std::memory_order_relaxed); }
uint64_t RadixPrefixTree::queries_total() const noexcept { return impl_->queries.load(std::memory_order_relaxed); }

void RadixPrefixTree::clear() {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->page_nodes.clear();
    impl_->leaves.clear();
    impl_->leaves_by_len.clear();
    impl_->current_ram_snapshot_bytes = 0;
    impl_->tick = 0;
}

} // namespace armature::cache
