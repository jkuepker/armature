// tests/unit/test_cache_production.cpp — Unit tests for the production superset of armature_cache /
// armature_runtime: RadixPrefixTree, ContinuousBatchScheduler, SsdStore (tail index, batch reads, async
// writeback, claims) and the load-aware DpRouterEngine.

#include "armature/cache.hpp"
#include "armature/dp_router.hpp"

#include "../test_check.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

using namespace armature;
using namespace armature::cache;

namespace {

std::string fresh_dir(const char* name) {
    const std::string dir = (std::filesystem::temp_directory_path() / name).string();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    return dir;
}

std::vector<int32_t> iota_tokens(int32_t first, size_t n) {
    std::vector<int32_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = first + static_cast<int32_t>(i);
    return v;
}

// ---------------------------------------------------------------------------------------------------
// align_resume_len_bitwise / ResumePolicy
// ---------------------------------------------------------------------------------------------------
void test_align_resume() {
    CHECK(align_resume_len_bitwise(17, 16, 0, 0, 0) == 16);
    CHECK(align_resume_len_bitwise(17, 16, 0, 0, 2) == 15);       // backs off so >= 2 rows remain
    CHECK(align_resume_len_bitwise(17, 40, 0, 0, 1) == 16);       // clamped to prompt_len - 1
    CHECK(align_resume_len_bitwise(2, 1, 0, 0, 2) == 0);          // prompt <= min_pass_rows
    CHECK(align_resume_len_bitwise(100, 0, 0, 0, 0) == 0);        // nothing to resume
    CHECK(align_resume_len_bitwise(100, 64, 64, 0, 0) == 64);     // exact snapshot
    CHECK(align_resume_len_bitwise(66, 64, 64, 0, 4) == 0);       // would need backoff beyond max_backoff
    CHECK(align_resume_len_bitwise(66, 64, 64, 2, 4) == 62);      // backoff 2 within max_backoff 2

    ResumePolicy p;
    p.granularity = 64;
    CHECK(p.floor_to_grid(130) == 128);
    CHECK(p.floor_to_grid(63) == 0);
    p.granularity = 1;
    CHECK(p.floor_to_grid(63) == 63);
    p.is_boundary = [](int32_t t) { return t == 7; };
    const std::vector<int32_t> toks = {1, 7, 2, 3, 7, 4};
    const auto b = find_snapshot_boundaries(toks.data(), static_cast<uint32_t>(toks.size()), p);
    CHECK(b.size() == 2 && b[0] == 2 && b[1] == 5);
    p.granularity = 4;
    const auto b4 = find_snapshot_boundaries(toks.data(), static_cast<uint32_t>(toks.size()), p);
    CHECK(b4.size() == 1 && b4[0] == 4); // 2 floors to 0 (dropped), 5 floors to 4
}

// ---------------------------------------------------------------------------------------------------
// RadixPrefixTree
// ---------------------------------------------------------------------------------------------------
void test_radix_prefix_tree_pages_and_leaves() {
    const Hash256 fp = blake3_hash("fp-radix", 8);
    RadixPrefixTree tree(fp, 4, 150);
    const auto toks16 = iota_tokens(1, 16);
    const std::vector<int32_t> pids = {10, 11, 12, 13};

    std::vector<Hash256> hashes;
    tree.insert_pages(toks16.data(), 4, pids.data(), false, &hashes);
    CHECK(hashes.size() == 4);
    CHECK(tree.page_node_count() == 4);
    CHECK(tree.cached_ram_pages_count() == 4);

    auto toks17 = iota_tokens(1, 17);
    ResumePolicy policy;
    RadixLookupResult r = tree.lookup(toks17.data(), 17, nullptr, false, policy);
    CHECK(r.matched_full_pages == 4);
    CHECK(r.ram_page_ids == pids);
    CHECK(r.effective_resume == 16 && r.raw_matched_tokens == 16);
    CHECK(r.all_pages_in_ram && r.any_from_ram && !r.any_from_ssd);
    CHECK(!r.has_leaf_snapshot);

    // require_snapshot => page-only matches are not enough.
    r = tree.lookup(toks17.data(), 17, nullptr, true, policy);
    CHECK(r.effective_resume == 0 && r.matched_full_pages == 0);

    // min_pass_rows / granularity shape the page-only resume point.
    policy.min_pass_rows = 2;
    r = tree.lookup(toks17.data(), 17, nullptr, false, policy);
    CHECK(r.effective_resume == 15);
    policy.granularity = 4;
    r = tree.lookup(toks17.data(), 17, nullptr, false, policy);
    CHECK(r.effective_resume == 12);
    policy = ResumePolicy{};

    // Prompt shorter than min_pass_rows never matches.
    policy.min_pass_rows = 17;
    r = tree.lookup(toks17.data(), 17, nullptr, false, policy);
    CHECK(r.effective_resume == 0);
    policy = ResumePolicy{};

    // Different build fingerprint never aliases.
    RadixPrefixTree other(blake3_hash("fp-other", 8), 4, 0);
    other.insert_pages(toks16.data(), 4, pids.data(), false);
    CHECK(other.lookup(toks17.data(), 17, nullptr, false, policy).matched_full_pages == 4);
    std::vector<Hash256> other_hashes;
    other.insert_pages(toks16.data(), 4, pids.data(), false, &other_hashes);
    CHECK(other_hashes[0] != hashes[0]);

    // Leaf snapshot in RAM, with a 150 B budget.
    auto snap_a = std::make_shared<int>(42);
    tree.insert_leaf_snapshot(toks16.data(), 16, snap_a, 100, false);
    CHECK(tree.leaf_count() == 1);
    CHECK(tree.ram_snapshot_bytes_used() == 100);
    r = tree.lookup(toks17.data(), 17, nullptr, true, policy);
    CHECK(r.has_leaf_snapshot && r.leaf_in_ram && !r.leaf_on_ssd);
    CHECK(r.snapshot_len == 16 && r.effective_resume == 16);
    auto got = tree.get_ram_leaf_snapshot_as<int>(r.leaf_entry_hash);
    CHECK(got && *got == 42);
    got.reset();

    // A second snapshot (100 B) evicts the LRU one (not on SSD => entry disappears entirely).
    const auto toks12 = iota_tokens(1, 12);
    auto snap_b = std::make_shared<int>(7);
    tree.insert_leaf_snapshot(toks12.data(), 12, snap_b, 100, false);
    CHECK(tree.leaf_count() == 1);
    CHECK(tree.ram_snapshot_bytes_used() == 100);
    r = tree.lookup(toks17.data(), 17, nullptr, true, policy);
    CHECK(r.has_leaf_snapshot && r.snapshot_len == 12);
    CHECK(snap_a.use_count() == 1); // tree released its reference

    // An SSD-resident leaf survives RAM eviction as an index entry.
    tree.insert_leaf_snapshot(toks16.data(), 16, std::make_shared<int>(1), 100, true);
    CHECK(tree.leaf_count() == 1); // the not-on-SSD 12-token leaf was LRU-evicted entirely
    tree.insert_leaf_snapshot(toks12.data(), 12, std::make_shared<int>(2), 100, false);
    // 16 was LRU-evicted from RAM but stays indexed because on_ssd.
    CHECK(tree.leaf_count() == 2);
    r = tree.lookup(toks17.data(), 17, nullptr, true, policy);
    CHECK(r.has_leaf_snapshot && r.snapshot_len == 16 && !r.leaf_in_ram && r.leaf_on_ssd);
    CHECK(r.any_from_ssd);
    CHECK(tree.ram_snapshot_bytes_used() <= 150);

    // Replacing an entry's RAM payload keeps the byte accounting exact.
    tree.insert_leaf_snapshot(toks12.data(), 12, std::make_shared<int>(3), 120, false);
    CHECK(tree.ram_snapshot_bytes_used() == 120);

    // A leaf whose only payload would be dropped never creates an index entry.
    const auto toks8 = iota_tokens(1, 8);
    const size_t before = tree.leaf_count();
    tree.insert_leaf_snapshot(toks8.data(), 8, nullptr, 0, false);
    CHECK(tree.leaf_count() == before);
    // Oversized payload (> budget) evicts everything and is still indexed.
    tree.evict_ram_snapshots_for_incoming(1000);
    CHECK(tree.ram_snapshot_bytes_used() == 0);
}

void test_radix_prefix_tree_refs_and_tiers() {
    const Hash256 fp = blake3_hash("fp-tier", 7);
    RadixPrefixTree tree(fp, 4, 0);
    const auto toks = iota_tokens(100, 12);
    const std::vector<int32_t> pids = {1, 2, 3};
    std::vector<Hash256> hs;
    tree.insert_pages(toks.data(), 3, pids.data(), false, &hs);

    Hash256 victim{};
    int32_t phys = -1;
    CHECK(tree.select_evictable_ram_page(&victim, &phys));
    CHECK(phys == 1 && victim == hs[0]); // oldest

    tree.add_page_ref(hs[0]);
    CHECK(tree.select_evictable_ram_page(&victim, &phys));
    CHECK(phys == 2);
    tree.release_page_ref(hs[0]);
    tree.release_page_ref(hs[0]); // extra release is a no-op (never underflows)
    tree.add_page_ref(hs[1]);
    tree.add_page_ref(hs[2]);
    CHECK(tree.select_evictable_ram_page(&victim, &phys) && phys == 1); // page 0 is evictable again
    tree.release_page_ref(hs[1]);
    tree.release_page_ref(hs[2]);

    // RAM eviction without SSD copy breaks the chain; with an SSD copy it stays matchable (ram id -1).
    ResumePolicy policy;
    tree.mark_page_evicted_from_ram(hs[2]);
    auto toks13 = iota_tokens(100, 13);
    RadixLookupResult r = tree.lookup(toks13.data(), 13, nullptr, false, policy);
    CHECK(r.matched_full_pages == 2 && r.effective_resume == 8);
    tree.mark_page_on_ssd(hs[2]);
    r = tree.lookup(toks13.data(), 13, nullptr, false, policy);
    CHECK(r.matched_full_pages == 3);
    CHECK(r.ram_page_ids.size() == 3 && r.ram_page_ids[2] == -1);
    CHECK(r.any_from_ssd && !r.all_pages_in_ram);
    tree.mark_page_in_ram(hs[2], 77);
    r = tree.lookup(toks13.data(), 13, nullptr, false, policy);
    CHECK(r.ram_page_ids[2] == 77 && r.all_pages_in_ram);

    CHECK(tree.queries_total() == 3 && tree.hits_total() == 3);
    tree.clear();
    CHECK(tree.page_node_count() == 0);
}

void test_radix_prefix_tree_with_ssd() {
    const std::string dir = fresh_dir("armature_test_radix_ssd");
    const Hash256 fp = blake3_hash("fp-ssd", 6);
    KVGeometrySpec spec{4, 2, 64, 0, 0, 0, 0};
    KVPoolGeometry geom;
    CHECK(KVPoolGeometry::compute(spec, KVDtype::BF16, 64, &geom).ok());
    SsdStore store;
    CHECK(store.open(dir, 64ULL * 1024 * 1024, fp, geom, {"fam_ssd", 1}).ok());

    const auto toks16 = iota_tokens(1, 16);
    RadixPrefixTree writer(fp, 4, 0);
    std::vector<Hash256> hs;
    writer.insert_pages(toks16.data(), 4, nullptr, false, &hs);
    AlignedBuffer buf;
    CHECK(AlignedBuffer::allocate(kSsdFileAlign, &buf).ok());
    for (size_t i = 0; i < hs.size(); ++i) {
        std::memset(buf.ptr, static_cast<int>(i + 1), kSsdFileAlign);
        CHECK(store.write_page(hs[i], buf.ptr, kSsdFileAlign).ok());
    }

    // A fresh tree (restart) discovers pages purely through the SsdStore.
    RadixPrefixTree reader(fp, 4, 0);
    auto toks17 = iota_tokens(1, 17);
    ResumePolicy policy;
    RadixLookupResult r = reader.lookup(toks17.data(), 17, &store, false, policy);
    CHECK(r.matched_full_pages == 4 && r.effective_resume == 16);
    CHECK(r.any_from_ssd && !r.all_pages_in_ram && !r.any_from_ram);
    for (int32_t id : r.ram_page_ids) CHECK(id == -1);
    CHECK(r.page_hashes == hs);

    // Persisted leaf tails are discovered via tail_prompt_lengths() across a restart.
    RecurrentStateSnapshot snap;
    snap.entry_hash     = hash_leaf_entry(fp, toks16.data(), 16);
    snap.build_fp       = fp;
    snap.prompt_len     = 16;
    snap.model_family   = "fam_ssd";
    snap.layout_version = 1;
    snap.num_sections   = 1;
    snap.sections[0]    = SnapshotSectionDesc{snapshot_tag('T', 'S', 'T', '0'), 0, 0, kSsdFileAlign};
    CHECK(AlignedBuffer::allocate(kSsdFileAlign, &snap.payload).ok());
    std::memset(snap.payload.ptr, 0x33, kSsdFileAlign);
    CHECK(store.write_leaf_snapshot(snap).ok());
    CHECK(store.tail_prompt_lengths() == std::vector<uint32_t>{16});

    RadixPrefixTree reader2(fp, 4, 0);
    r = reader2.lookup(toks17.data(), 17, &store, true, policy);
    CHECK(r.has_leaf_snapshot && r.leaf_on_ssd && !r.leaf_in_ram);
    CHECK(r.snapshot_len == 16 && r.effective_resume == 16);
    CHECK(r.leaf_entry_hash == snap.entry_hash);

    store.close();
    // A closed store contributes nothing.
    r = reader2.lookup(toks17.data(), 17, &store, true, policy);
    CHECK(!r.has_leaf_snapshot && r.matched_full_pages == 0);
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

// ---------------------------------------------------------------------------------------------------
// ContinuousBatchScheduler
// ---------------------------------------------------------------------------------------------------
struct FakeKV final : SchedulerKVBackend {
    std::set<uint32_t> live;
    uint32_t acquired = 0, released = 0;
    uint32_t match_tokens = 0;
    bool     fail_acquire = false;
    Status   capacity_status = Status::Ok();
    std::vector<std::pair<uint32_t, uint32_t>> snaps; // (seq_id, prompt_len)
    uint32_t last_seq_len = 0;

    Status acquire_slot(uint32_t id) override {
        if (fail_acquire) return Status::Err(ErrorCode::Busy, "no slot");
        CHECK(live.insert(id).second);
        ++acquired;
        return Status::Ok();
    }
    void release_slot(uint32_t id) override {
        CHECK(live.erase(id) == 1);
        ++released;
    }
    Status lookup_and_restore(uint32_t, const int32_t*, uint32_t, SchedulerPrefixMatch* out) override {
        out->matched_tokens = match_tokens;
        return Status::Ok();
    }
    Status ensure_capacity(uint32_t, uint32_t) override { return capacity_status; }
    void   set_seq_len(uint32_t, uint32_t len) override { last_seq_len = len; }
    Status capture_prompt_snapshot(uint32_t id, const int32_t*, uint32_t len, bool) override {
        snaps.emplace_back(id, len);
        return Status::Ok();
    }
};

EngineConfig sched_cfg() {
    EngineConfig cfg;
    cfg.max_num_seqs        = 2;
    cfg.prefill_chunk       = 128;
    cfg.busy_chunk          = 64;
    cfg.max_model_len       = 4096;
    cfg.enable_prefix_cache = true;
    return cfg;
}

GenerationRequest make_req(uint64_t id, size_t prompt_len, uint32_t max_tokens) {
    GenerationRequest r;
    r.request_id    = id;
    r.prompt_tokens = iota_tokens(1, prompt_len);
    r.sampling.max_tokens = max_tokens;
    return r;
}

struct Events {
    std::vector<TokenStreamEvent> evs;
    TokenCallback cb() { return [this](const TokenStreamEvent& e) { evs.push_back(e); }; }
};

void test_scheduler_lifecycle_simple() {
    FakeKV kv;
    ContinuousBatchScheduler sched(sched_cfg(), kv, SchedulerHooks::simple({99}));
    Events ev;
    CHECK(sched.enqueue(make_req(5, 300, 3), ev.cb()).ok());
    CHECK(!sched.enqueue(GenerationRequest{}, ev.cb()).ok());           // empty prompt
    CHECK(sched.enqueue(make_req(6, 5000, 1), ev.cb()).code == ErrorCode::ContextOverflow);
    CHECK(sched.num_waiting() == 1 && sched.has_work());

    SchedulerStepPlan plan;
    CHECK(sched.schedule_next_step(&plan).ok());
    CHECK(plan.decode_tasks.empty() && plan.prefill_tasks.size() == 1);
    CHECK(plan.prefill_tasks[0].chunk_start == 0 && plan.prefill_tasks[0].chunk_tokens == 128);
    CHECK(!plan.prefill_tasks[0].is_final_chunk && plan.prefill_tasks[0].request_id == 5);
    const uint32_t slot = plan.prefill_tasks[0].slot_id;
    CHECK(kv.acquired == 1 && sched.num_running() == 1);

    CHECK(sched.complete_prefill_chunk(slot, 128).ok());
    CHECK(kv.last_seq_len == 128);
    CHECK(sched.schedule_next_step(&plan).ok());
    CHECK(plan.prefill_tasks.size() == 1 && plan.prefill_tasks[0].chunk_start == 128 &&
          plan.prefill_tasks[0].chunk_tokens == 128);
    CHECK(sched.complete_prefill_chunk(slot, 128).ok());
    CHECK(sched.schedule_next_step(&plan).ok());
    CHECK(plan.prefill_tasks[0].chunk_start == 256 && plan.prefill_tasks[0].chunk_tokens == 44 &&
          plan.prefill_tasks[0].is_final_chunk);
    CHECK(kv.snaps.empty());
    CHECK(sched.complete_prefill_chunk(slot, 44, /*first_sampled_token=*/7).ok());
    CHECK(kv.snaps.size() == 1 && kv.snaps[0].second == 300); // immediate snapshot at prefill end
    CHECK(ev.evs.size() == 1 && ev.evs[0].token_ids == std::vector<int32_t>{7});

    CHECK(sched.schedule_next_step(&plan).ok());
    CHECK(plan.prefill_tasks.empty() && plan.decode_tasks.size() == 1);
    CHECK(plan.decode_tasks[0].pos0 == 300 && plan.decode_tasks[0].last_token == 7);
    const int32_t t8 = 8;
    CHECK(sched.commit_decode_tokens(slot, &t8, 1).ok());
    CHECK(sched.schedule_next_step(&plan).ok());
    CHECK(plan.decode_tasks[0].pos0 == 301);
    const int32_t t9 = 9;
    CHECK(sched.commit_decode_tokens(slot, &t9, 1).ok());

    CHECK(ev.evs.size() == 3);
    CHECK(ev.evs[2].finish_reason == FinishReason::Length);
    CHECK(ev.evs[2].metrics.prompt_tokens == 300 && ev.evs[2].metrics.completion_tokens == 3);
    CHECK(kv.released == 1 && kv.live.empty() && sched.num_running() == 0 && !sched.has_work());
    CHECK(!sched.commit_decode_tokens(slot, &t9, 1).ok()); // slot no longer decoding
    CHECK(!sched.complete_prefill_chunk(slot, 1).ok());

    const PrometheusSnapshot m = sched.metrics_snapshot();
    CHECK(m.prompt_tokens_total == 300 && m.generation_tokens_total == 3);
    CHECK(m.prefix_cache_queries_tot == 1 && m.prefix_cache_hits_total == 0 && !m.spec_enabled);
    const auto slots = sched.slots_status();
    CHECK(slots.size() == 2 && !slots[0].is_processing && slots[0].n_ctx == 4096);
}

void test_scheduler_prefix_hit_stop_and_cancel() {
    // Prefix hit: resume from the restored cursor; a bogus match (>= prompt_len) is a miss.
    {
        FakeKV kv;
        kv.match_tokens = 128;
        ContinuousBatchScheduler sched(sched_cfg(), kv, SchedulerHooks::simple({99}));
        Events ev;
        CHECK(sched.enqueue(make_req(1, 300, 4), ev.cb()).ok());
        SchedulerStepPlan plan;
        CHECK(sched.schedule_next_step(&plan).ok());
        CHECK(plan.prefill_tasks[0].chunk_start == 128 && plan.prefill_tasks[0].chunk_tokens == 128);
        CHECK(sched.metrics_snapshot().prefix_cache_hits_total == 1);
        CHECK(sched.slots_status()[plan.prefill_tasks[0].slot_id].cached_tokens == 128);

        FakeKV kv2;
        kv2.match_tokens = 300;
        ContinuousBatchScheduler s2(sched_cfg(), kv2, SchedulerHooks::simple({}));
        Events ev2;
        CHECK(s2.enqueue(make_req(1, 300, 4), ev2.cb()).ok());
        CHECK(s2.schedule_next_step(&plan).ok());
        CHECK(plan.prefill_tasks[0].chunk_start == 0);
        CHECK(kv2.last_seq_len == 0 && s2.metrics_snapshot().prefix_cache_hits_total == 0);
    }
    // EOS / stop ids / ignore_eos / min_tokens.
    {
        FakeKV kv;
        ContinuousBatchScheduler sched(sched_cfg(), kv, SchedulerHooks::simple({99}));
        Events ev;
        GenerationRequest r = make_req(1, 10, 50);
        r.sampling.stop_token_ids = {55};
        CHECK(sched.enqueue(r, ev.cb()).ok());
        GenerationRequest ig = make_req(2, 10, 3);
        ig.sampling.ignore_eos = true;
        Events ev_ig;
        CHECK(sched.enqueue(ig, ev_ig.cb()).ok());
        SchedulerStepPlan plan;
        CHECK(sched.schedule_next_step(&plan).ok());
        CHECK(plan.prefill_tasks.size() == 2);
        const uint32_t s0 = plan.prefill_tasks[0].slot_id, s1 = plan.prefill_tasks[1].slot_id;
        CHECK(sched.complete_prefill_chunk(s0, 10, 3).ok());
        CHECK(sched.complete_prefill_chunk(s1, 10, 3).ok());
        const int32_t eos = 99;
        CHECK(sched.commit_decode_tokens(s0, &eos, 1).ok());
        CHECK(ev.evs.back().finish_reason == FinishReason::Stop);
        CHECK(ev.evs.back().token_ids == std::vector<int32_t>{99});
        CHECK(sched.commit_decode_tokens(s1, &eos, 1).ok());      // ignored (ignore_eos), 2 of 3 tokens
        CHECK(ev_ig.evs.back().finish_reason == FinishReason::None);
        const int32_t burst[2] = {5, 6};
        CHECK(sched.commit_decode_tokens(s1, burst, 2).ok());     // hits max_tokens mid-burst
        CHECK(ev_ig.evs.back().finish_reason == FinishReason::Length);
        CHECK(ev_ig.evs.back().token_ids.size() == 1);            // truncated at the finishing token
        CHECK(kv.live.empty());
    }
    // Cancellation of a waiting request and of an active request; capacity failure => Error.
    {
        FakeKV kv;
        ContinuousBatchScheduler sched(sched_cfg(), kv, SchedulerHooks::simple({}));
        Events ev;
        GenerationRequest w = make_req(1, 10, 5);
        w.cancel_flag = std::make_shared<std::atomic<bool>>(true);
        CHECK(sched.enqueue(w, ev.cb()).ok());
        SchedulerStepPlan plan;
        CHECK(sched.schedule_next_step(&plan).ok());
        CHECK(ev.evs.size() == 1 && ev.evs[0].finish_reason == FinishReason::Cancelled);
        CHECK(kv.acquired == 0 && plan.empty());

        GenerationRequest a = make_req(2, 10, 5);
        a.cancel_flag = std::make_shared<std::atomic<bool>>(false);
        Events ev2;
        CHECK(sched.enqueue(a, ev2.cb()).ok());
        CHECK(sched.schedule_next_step(&plan).ok());
        CHECK(kv.acquired == 1);
        a.cancel_flag->store(true);
        CHECK(sched.schedule_next_step(&plan).ok());
        CHECK(ev2.evs.size() == 1 && ev2.evs[0].finish_reason == FinishReason::Cancelled);
        CHECK(kv.live.empty() && plan.empty());

        kv.capacity_status = Status::Err(ErrorCode::OutOfMemory, "no pages");
        Events ev3;
        CHECK(sched.enqueue(make_req(3, 10, 5), ev3.cb()).ok());
        CHECK(sched.schedule_next_step(&plan).ok());
        CHECK(ev3.evs.size() == 1 && ev3.evs[0].finish_reason == FinishReason::Error);
        CHECK(ev3.evs[0].error_message == "no pages" && kv.live.empty());

        // Backend busy: request stays queued, nothing leaks.
        kv.capacity_status = Status::Ok();
        kv.fail_acquire = true;
        Events ev4;
        CHECK(sched.enqueue(make_req(4, 10, 5), ev4.cb()).ok());
        CHECK(sched.schedule_next_step(&plan).ok());
        CHECK(plan.empty() && sched.num_waiting() == 1 && sched.num_running() == 0);
        kv.fail_acquire = false;
        CHECK(sched.schedule_next_step(&plan).ok());
        CHECK(plan.prefill_tasks.size() == 1 && sched.num_waiting() == 0);
    }
}

void test_scheduler_chunk_shaping() {
    EngineConfig cfg = sched_cfg();
    cfg.prefill_chunk = 300;
    cfg.busy_chunk    = 300;
    SchedulerStepPlan plan;
    {   // Resume grid: non-final chunk ends on a multiple of 64.
        FakeKV kv;
        ContinuousBatchScheduler s(cfg, kv, SchedulerHooks::simple({}, 0, 64));
        Events ev;
        CHECK(s.enqueue(make_req(1, 1000, 1), ev.cb()).ok());
        CHECK(s.schedule_next_step(&plan).ok());
        CHECK(plan.prefill_tasks[0].chunk_tokens == 256);
    }
    {   // min_pass_rows: never leave a remainder in [1, 16).
        FakeKV kv;
        ContinuousBatchScheduler s(cfg, kv, SchedulerHooks::simple({}, 16, 1));
        Events ev;
        CHECK(s.enqueue(make_req(1, 310, 1), ev.cb()).ok());
        CHECK(s.schedule_next_step(&plan).ok());
        CHECK(plan.prefill_tasks[0].chunk_tokens == 294);
    }
    {   // Balanced chunks: 1000 @ cap 400 => 3 chunks of ~334 (no tiny tail).
        FakeKV kv;
        EngineConfig c2 = sched_cfg();
        c2.prefill_chunk = 400;
        c2.busy_chunk    = 400;
        ContinuousBatchScheduler s(c2, kv, SchedulerHooks::packed_deferred({}));
        Events ev;
        CHECK(s.enqueue(make_req(1, 1000, 1), ev.cb()).ok());
        CHECK(s.schedule_next_step(&plan).ok());
        CHECK(plan.prefill_tasks[0].chunk_tokens == 334);
        s.set_max_chunk_rows(200);
        CHECK(s.max_chunk_rows() == 200);
    }
    {   // set_max_chunk_rows overrides prefill_chunk.
        FakeKV kv;
        ContinuousBatchScheduler s(cfg, kv, SchedulerHooks::simple({}));
        s.set_max_chunk_rows(50);
        Events ev;
        CHECK(s.enqueue(make_req(1, 200, 1), ev.cb()).ok());
        CHECK(s.schedule_next_step(&plan).ok());
        CHECK(plan.prefill_tasks[0].chunk_tokens == 50);
    }
    {   // Busy decode throttles prefill to busy_chunk unless strict_rows_exact.
        for (const bool strict : {false, true}) {
            FakeKV kv;
            EngineConfig c3 = sched_cfg();
            c3.prefill_chunk     = 128;
            c3.busy_chunk        = 32;
            c3.strict_rows_exact = strict;
            ContinuousBatchScheduler s(c3, kv, SchedulerHooks::simple({}));
            Events e1, e2;
            CHECK(s.enqueue(make_req(1, 8, 9), e1.cb()).ok());
            CHECK(s.schedule_next_step(&plan).ok());
            CHECK(s.complete_prefill_chunk(plan.prefill_tasks[0].slot_id, 8, 1).ok());
            CHECK(s.enqueue(make_req(2, 200, 9), e2.cb()).ok());
            CHECK(s.schedule_next_step(&plan).ok());
            CHECK(plan.decode_tasks.size() == 1 && plan.prefill_tasks.size() == 1);
            CHECK(plan.prefill_tasks[0].chunk_tokens == (strict ? 128u : 32u));
        }
    }
}

void test_scheduler_deferred_snapshot() {
    EngineConfig cfg = sched_cfg();
    cfg.prefill_chunk = 4096;
    {   // Deferred: capture only after enough decode steps, exactly once, after the token callback.
        FakeKV kv;
        ContinuousBatchScheduler s(cfg, kv, SchedulerHooks::packed_deferred({}));
        Events ev;
        CHECK(s.enqueue(make_req(1, 300, 50), ev.cb()).ok());
        SchedulerStepPlan plan;
        CHECK(s.schedule_next_step(&plan).ok());
        const uint32_t slot = plan.prefill_tasks[0].slot_id;
        CHECK(s.complete_prefill_chunk(slot, 300, 1).ok());
        CHECK(kv.snaps.empty());
        const int32_t t = 2;
        CHECK(s.commit_decode_tokens(slot, &t, 1).ok());
        CHECK(s.commit_decode_tokens(slot, &t, 1).ok());
        CHECK(kv.snaps.empty());
        CHECK(s.commit_decode_tokens(slot, &t, 1).ok());
        CHECK(kv.snaps.size() == 1 && kv.snaps[0].second == 300);
        for (int i = 0; i < 5; ++i) CHECK(s.commit_decode_tokens(slot, &t, 1).ok());
        CHECK(kv.snaps.size() == 1);
    }
    {   // Short request: snapshot is captured BEFORE the slot is released.
        FakeKV kv;
        ContinuousBatchScheduler s(cfg, kv, SchedulerHooks::packed_deferred({}));
        Events ev;
        CHECK(s.enqueue(make_req(1, 64, 1), ev.cb()).ok());
        SchedulerStepPlan plan;
        CHECK(s.schedule_next_step(&plan).ok());
        CHECK(s.complete_prefill_chunk(plan.prefill_tasks[0].slot_id, 64, 5).ok());
        CHECK(ev.evs.back().finish_reason == FinishReason::Length);
        CHECK(kv.snaps.size() == 1 && kv.released == 1);
    }
    {   // Cancelled request never snapshots.
        FakeKV kv;
        ContinuousBatchScheduler s(cfg, kv, SchedulerHooks::packed_deferred({}));
        Events ev;
        GenerationRequest r = make_req(1, 64, 50);
        r.cancel_flag = std::make_shared<std::atomic<bool>>(false);
        CHECK(s.enqueue(r, ev.cb()).ok());
        SchedulerStepPlan plan;
        CHECK(s.schedule_next_step(&plan).ok());
        CHECK(s.complete_prefill_chunk(plan.prefill_tasks[0].slot_id, 64, 5).ok());
        r.cancel_flag->store(true);
        CHECK(s.schedule_next_step(&plan).ok());
        CHECK(kv.snaps.empty() && kv.released == 1);
    }
    {   // Zero spec accounting + step timing.
        FakeKV kv;
        ContinuousBatchScheduler s(cfg, kv, SchedulerHooks::simple({}));
        Events ev;
        CHECK(s.enqueue(make_req(1, 16, 50), ev.cb()).ok());
        SchedulerStepPlan plan;
        CHECK(s.schedule_next_step(&plan).ok());
        const uint32_t slot = plan.prefill_tasks[0].slot_id;
        CHECK(s.complete_prefill_chunk(slot, 16, 1).ok());
        const int32_t burst[3] = {4, 5, 6};
        CHECK(s.commit_decode_tokens(slot, burst, 3, /*proposed=*/4, /*accepted=*/2, /*suffix=*/true).ok());
        s.record_gpu_step_time(0.5);
        s.record_gpu_step_time(-1.0);
        const PrometheusSnapshot m = s.metrics_snapshot();
        CHECK(m.spec_draft_tokens_total == 4 && m.spec_accepted_total == 2 && m.spec_drafts_total == 1);
        CHECK(m.suffix_draft_tokens_tot == 4 && m.suffix_accepted_tot == 2);
        CHECK(m.gpu_step_count == 2 && m.gpu_step_seconds_sum > 0.49 && m.gpu_step_seconds_sum < 0.51);
        CHECK(!s.commit_decode_tokens(slot, nullptr, 1).ok());
    }
}

// ---------------------------------------------------------------------------------------------------
// SsdStore
// ---------------------------------------------------------------------------------------------------
void fill_snap(RecurrentStateSnapshot* s, const Hash256& fp, const std::string& fam, uint32_t plen,
               const char* key, uint8_t fill) {
    s->entry_hash     = blake3_hash(key, std::strlen(key));
    s->build_fp       = fp;
    s->prompt_len     = plen;
    s->model_family   = fam;
    s->layout_version = 1;
    s->num_sections   = 1;
    s->sections[0]    = SnapshotSectionDesc{snapshot_tag('T', 'S', 'T', '1'), 0, 0, kSsdFileAlign};
    CHECK(AlignedBuffer::allocate(kSsdFileAlign, &s->payload).ok());
    std::memset(s->payload.ptr, fill, kSsdFileAlign);
}

KVPoolGeometry small_geom() {
    KVGeometrySpec spec{4, 2, 64, 0, 0, 0, 0};
    KVPoolGeometry geom;
    CHECK(KVPoolGeometry::compute(spec, KVDtype::BF16, 64, &geom).ok());
    return geom;
}

void test_ssd_tail_index_and_restart() {
    const std::string dir = fresh_dir("armature_test_ssd_tails");
    const Hash256 fp = blake3_hash("fp-tails", 8);
    const KVPoolGeometry geom = small_geom();
    const SsdStoreIdentity ident{"fam_tails", 1};

    RecurrentStateSnapshot a, b, c;
    fill_snap(&a, fp, "fam_tails", 64, "tail_a", 0x11);
    fill_snap(&b, fp, "fam_tails", 128, "tail_b", 0x22);
    fill_snap(&c, fp, "fam_tails", 64, "tail_c", 0x33); // duplicate prompt_len => unique output
    {
        SsdStore s;
        CHECK(s.tail_prompt_lengths().empty());           // closed store
        CHECK(s.open(dir, 64ULL * 1024 * 1024, fp, geom, ident, 2).ok());
        CHECK(s.write_leaf_snapshot(a).ok());
        CHECK(s.write_leaf_snapshot(b).ok());
        CHECK(s.write_leaf_snapshot(c).ok());
        CHECK((s.tail_prompt_lengths() == std::vector<uint32_t>{64, 128}));
        CHECK(s.stats().writes_total == 3);
        s.close();
        CHECK(s.tail_prompt_lengths().empty());
    }
    {   // Restart: tails re-indexed from validated headers.
        SsdStore s;
        CHECK(s.open(dir, 64ULL * 1024 * 1024, fp, geom, ident).ok());
        CHECK((s.tail_prompt_lengths() == std::vector<uint32_t>{64, 128}));
        RecurrentStateSnapshot out;
        CHECK(s.read_leaf_snapshot(b.entry_hash, &out).ok());
        CHECK(out.prompt_len == 128 && out.payload.ptr[0] == 0x22);
        s.close();
    }
    {   // Foreign build fingerprint / family: nothing advertised.
        SsdStore s;
        CHECK(s.open(dir, 64ULL * 1024 * 1024, blake3_hash("other", 5), geom, ident).ok());
        CHECK(s.tail_prompt_lengths().empty());
        s.close();
        CHECK(s.open(dir, 64ULL * 1024 * 1024, fp, geom, SsdStoreIdentity{"another_family", 1}).ok());
        CHECK(s.tail_prompt_lengths().empty());
        RecurrentStateSnapshot out;
        CHECK(!s.read_leaf_snapshot(b.entry_hash, &out).ok());
        s.close();
    }
    {   // Corrupt header (magic) of tail_b => skipped by the index and rejected by read.
        const std::string path = dir + "/" + hash_to_hex(b.entry_hash) + ".idt";
        {
            std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
            CHECK(f.good());
            const char x = 'X';
            f.seekp(0);
            f.write(&x, 1);
        }
        SsdStore s;
        CHECK(s.open(dir, 64ULL * 1024 * 1024, fp, geom, ident).ok());
        CHECK((s.tail_prompt_lengths() == std::vector<uint32_t>{64}));
        RecurrentStateSnapshot out;
        CHECK(!s.read_leaf_snapshot(b.entry_hash, &out).ok());
        // Truncated file (< header): never allocates / reads past EOF.
        const std::string path_a = dir + "/" + hash_to_hex(a.entry_hash) + ".idt";
        std::filesystem::resize_file(path_a, 100);
        CHECK(!s.read_leaf_snapshot(a.entry_hash, &out).ok());
        s.close();
        SsdStore s2;
        CHECK(s2.open(dir, 64ULL * 1024 * 1024, fp, geom, ident).ok());
        CHECK((s2.tail_prompt_lengths() == std::vector<uint32_t>{64})); // only tail_c (len 64) remains valid
        s2.close();
    }
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

void test_ssd_batch_reads_and_modes() {
    const std::string dir = fresh_dir("armature_test_ssd_batch");
    const Hash256 fp = blake3_hash("fp-batch", 8);
    const KVPoolGeometry geom = small_geom();
    SsdStore s;
    s.set_force_buffered_io(true);
    CHECK(s.open(dir, 64ULL * 1024 * 1024, fp, geom, {"fam_batch", 1}, 3).ok());

    constexpr size_t kN = 6;
    std::vector<Hash256> keys;
    AlignedBuffer src;
    CHECK(AlignedBuffer::allocate(kSsdFileAlign, &src).ok());
    for (size_t i = 0; i < kN; ++i) {
        keys.push_back(blake3_hash(&i, sizeof(i)));
        std::memset(src.ptr, static_cast<int>(0x40 + i), kSsdFileAlign);
        CHECK(s.write_page(keys[i], src.ptr, kSsdFileAlign).ok());
    }
    std::vector<AlignedBuffer> dst(kN);
    std::vector<void*> ptrs;
    for (auto& d : dst) {
        CHECK(AlignedBuffer::allocate(kSsdFileAlign, &d).ok());
        ptrs.push_back(d.ptr);
    }
    uint64_t total = 0;
    double ms = -1.0;
    CHECK(s.read_pages_batch(keys, ptrs, kSsdFileAlign, &total, &ms).ok());
    CHECK(total == kN * 2 * kSsdFileAlign && ms >= 0.0);
    for (size_t i = 0; i < kN; ++i) CHECK(static_cast<size_t>(dst[i].ptr[17]) == 0x40 + i);

    // Argument validation and first-error reporting.
    CHECK(!s.read_pages_batch(keys, {ptrs[0]}, kSsdFileAlign).ok());
    CHECK(!s.read_pages_batch(keys, ptrs, 100).ok());
    CHECK(s.read_pages_batch({}, {}, kSsdFileAlign).ok());
    std::vector<Hash256> with_missing = keys;
    with_missing[2] = blake3_hash("missing", 7);
    CHECK(!s.read_pages_batch(with_missing, ptrs, kSsdFileAlign).ok());

    const SsdStoreStats st = s.stats();
    CHECK(st.direct_io_opens == 0 && st.buffered_fallback_opens > 0);
    CHECK(st.writes_total == kN && st.hits >= kN && st.misses >= 1);
    CHECK(st.disk_bytes == kN * 2 * kSsdFileAlign);

    // Quota eviction counts evictions and keeps disk_bytes within budget.
    SsdStore q;
    std::error_code qec;
    std::filesystem::remove_all(dir + "_q", qec);
    CHECK(q.open(dir + "_q", 3 * 2 * kSsdFileAlign, fp, geom, {"fam_batch", 1}).ok());
    for (size_t i = 0; i < kN; ++i) CHECK(q.write_page(keys[i], src.ptr, kSsdFileAlign).ok());
    CHECK(q.stats().disk_bytes <= 3 * 2 * kSsdFileAlign);
    CHECK(q.stats().evictions_total == kN - 3);
    CHECK(!q.has_page(keys[0]) && q.has_page(keys[kN - 1]));
    q.close();

    s.close();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::remove_all(dir + "_q", ec);
}

void test_ssd_async_writes_claims_and_close() {
    const std::string dir = fresh_dir("armature_test_ssd_async");
    const Hash256 fp = blake3_hash("fp-async", 8);
    SsdStore s;
    CHECK(!s.try_enqueue_async_write(10, [] {}));           // closed: dropped
    CHECK(s.dropped_writes_total() == 1);
    CHECK(s.open(dir, 64ULL * 1024 * 1024, fp, small_geom(), {"fam_async", 1}, 2).ok());

    const Hash256 k = blake3_hash("claim", 5);
    CHECK(s.try_claim_async_write(k));
    CHECK(!s.try_claim_async_write(k));
    s.release_async_write_claim(k);
    CHECK(s.try_claim_async_write(k));
    s.release_async_write_claim(k);

    CHECK(s.max_pending_write_bytes() == SsdStore::kDefaultMaxPendingWriteBytes);
    s.set_max_pending_write_bytes(1000);
    std::atomic<bool> gate{false};
    std::atomic<int>  ran{0};
    CHECK(s.try_enqueue_async_write(600, [&] {
        while (!gate.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        ran.fetch_add(1);
    }));
    CHECK(s.pending_write_bytes() == 600);
    CHECK(!s.try_enqueue_async_write(600, [&] { ran.fetch_add(100); })); // would exceed the cap
    CHECK(s.try_enqueue_async_write(400, [&] { ran.fetch_add(1); }));    // exactly fits
    CHECK(!s.try_enqueue_async_write(2000, [] {}));                       // larger than the whole cap
    CHECK(s.dropped_writes_total() == 3);
    CHECK(s.pending_write_bytes() <= 1000);
    gate.store(true);
    s.flush_pending();
    CHECK(ran.load() == 2 && s.pending_write_bytes() == 0);
    CHECK(s.stats().dropped_writes_total == 3);

    // Priority reads run on the pool and are covered by flush_pending().
    std::atomic<int> pr{0};
    for (int i = 0; i < 8; ++i) s.enqueue_priority_read([&] { pr.fetch_add(1); });
    s.flush_pending();
    CHECK(pr.load() == 8);

    // close() drains queued jobs before joining workers (jobs may still use the store).
    std::atomic<int> drained{0};
    const Hash256 pk = blake3_hash("pg", 2);
    AlignedBuffer buf;
    CHECK(AlignedBuffer::allocate(kSsdFileAlign, &buf).ok());
    std::memset(buf.ptr, 0x5C, kSsdFileAlign);
    s.set_max_pending_write_bytes(1ULL << 30);
    for (int i = 0; i < 4; ++i) {
        CHECK(s.try_enqueue_async_write(kSsdFileAlign, [&] {
            CHECK(s.write_page(pk, buf.ptr, kSsdFileAlign).ok());
            drained.fetch_add(1);
        }));
    }
    s.close();
    CHECK(drained.load() == 4);
    CHECK(!s.is_open());
    // Priority read on a closed store runs inline (continuation never lost).
    int inline_ran = 0;
    s.enqueue_priority_read([&] { ++inline_ran; });
    CHECK(inline_ran == 1);

    // Re-open picks the drained write up and workers restart cleanly.
    CHECK(s.open(dir, 64ULL * 1024 * 1024, fp, small_geom(), {"fam_async", 1}).ok());
    CHECK(s.has_page(pk));
    s.close();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

// ---------------------------------------------------------------------------------------------------
// DpRouterEngine
// ---------------------------------------------------------------------------------------------------
struct FakeShared {
    std::mutex mu;
    std::vector<std::pair<uint64_t, TokenCallback>> held;
    std::atomic<uint32_t> plp_calls{0};
    std::atomic<uint32_t> submits{0};
    std::atomic<uint32_t> stops{0};
    uint32_t max_seqs = 16;
    void finish_all() {
        std::vector<std::pair<uint64_t, TokenCallback>> take;
        {
            std::lock_guard<std::mutex> lk(mu);
            take.swap(held);
        }
        TokenStreamEvent ev;
        ev.finish_reason = FinishReason::Stop;
        for (auto& h : take) h.second(ev);
    }
};

class FakeEngine final : public Engine {
public:
    explicit FakeEngine(std::shared_ptr<FakeShared> s) : s_(std::move(s)) {}
    std::string family() const override { return "fake"; }
    Status start() override { ready_.store(true); return Status::Ok(); }
    void   stop() override { ready_.store(false); s_->stops.fetch_add(1); }
    bool   is_ready() const noexcept override { return ready_.load(); }
    Status submit(GenerationRequest req, TokenCallback cb) override {
        std::lock_guard<std::mutex> lk(s_->mu);
        s_->held.emplace_back(req.request_id, std::move(cb));
        s_->submits.fetch_add(1);
        return Status::Ok();
    }
    Status eval_prompt_logprobs(const std::vector<int32_t>&, uint32_t, PromptLogprobsResult*) override {
        s_->plp_calls.fetch_add(1);
        return Status::Ok();
    }
    PrometheusSnapshot metrics_snapshot() const override {
        PrometheusSnapshot m;
        m.prompt_tokens_total = 3;
        m.requests_waiting    = 1;
        ExtraMetric c; c.name = "hits_total"; c.type = "counter"; c.is_int = true; c.int_val = 5; c.value = 5;
        ExtraMetric g; g.name = "vram_used_bytes"; g.type = "gauge"; g.is_int = true; g.int_val = 10; g.value = 10;
        ExtraMetric a; a.name = "arch"; a.type = "gauge"; a.labels = "family=\"x\""; a.value = 1;
        m.extra_metrics = {c, g, a};
        return m;
    }
    std::vector<SlotStatus> slots_status() const override {
        SlotStatus st; st.id = 3; return {st};
    }
    ServerInfo server_info() const override {
        ServerInfo i;
        i.max_num_seqs  = s_->max_seqs;
        i.max_model_len = 1000 + s_->max_seqs;
        return i;
    }
private:
    std::shared_ptr<FakeShared> s_;
    std::atomic<bool> ready_{false};
};

struct DpFixture {
    std::vector<std::shared_ptr<FakeShared>> shared;
    std::unique_ptr<DpRouterEngine> dp;
    explicit DpFixture(size_t n, uint32_t skew = 0, uint32_t max_seqs = 16) {
        std::vector<std::unique_ptr<Engine>> reps;
        for (size_t i = 0; i < n; ++i) {
            shared.push_back(std::make_shared<FakeShared>());
            shared.back()->max_seqs = max_seqs;
            reps.push_back(std::make_unique<FakeEngine>(shared.back()));
        }
        CHECK(DpRouterEngine::create_from_replicas(std::move(reps), &dp, {}, skew).ok());
        CHECK(dp->start().ok());
    }
};

GenerationRequest dp_req(uint64_t id, int32_t salt) {
    GenerationRequest r;
    r.request_id    = id;
    r.prompt_tokens = {salt, salt + 1, salt + 2, salt + 3, salt + 4, salt + 5, salt + 6, salt + 7};
    return r;
}

void test_dp_router_balance_and_lifetime() {
    // c=4 over 2 replicas => exactly 2+2; c=16 over 2 => 8+8.
    for (const size_t reqs : {4u, 16u}) {
        DpFixture f(2);
        for (uint64_t i = 1; i <= reqs; ++i) CHECK(f.dp->submit(dp_req(i, static_cast<int32_t>(i * 31)), nullptr).ok());
        CHECK(f.dp->active_requests(0) == reqs / 2 && f.dp->active_requests(1) == reqs / 2);
        CHECK(f.dp->routed_count(0) + f.dp->routed_count(1) == reqs);
        CHECK(f.dp->total_active_requests() == reqs);
        CHECK(f.dp->active_requests(9) == 0 && f.dp->routed_count(9) == 0);
        for (auto& s : f.shared) s->finish_all();
        CHECK(f.dp->total_active_requests() == 0);
    }
    // Saturated replicas are avoided even when they are the prefix-home replica.
    {
        DpFixture f(2, /*skew=*/100, /*max_seqs=*/1);
        CHECK(f.dp->submit(dp_req(1, 5), nullptr).ok());
        CHECK(f.dp->submit(dp_req(2, 5), nullptr).ok()); // identical (warm) prefix, home replica saturated
        CHECK(f.dp->active_requests(0) == 1 && f.dp->active_requests(1) == 1);
        for (auto& s : f.shared) s->finish_all();
    }
    // Warm prefix stays on its home replica when skew allows it.
    {
        DpFixture f(2, /*skew=*/4);
        CHECK(f.dp->submit(dp_req(1, 9), nullptr).ok());
        const size_t home = *f.dp->replica_for_request(1);
        CHECK(f.dp->submit(dp_req(2, 9), nullptr).ok());
        CHECK(*f.dp->replica_for_request(2) == home);
        for (auto& s : f.shared) s->finish_all();
    }
    // Late terminal callbacks after the router is destroyed must be safe (no dangling router state).
    {
        auto shared = std::make_shared<FakeShared>();
        std::atomic<int> user_events{0};
        {
            std::vector<std::unique_ptr<Engine>> reps;
            reps.push_back(std::make_unique<FakeEngine>(shared));
            std::unique_ptr<DpRouterEngine> dp;
            CHECK(DpRouterEngine::create_from_replicas(std::move(reps), &dp).ok());
            CHECK(dp->start().ok());
            CHECK(dp->submit(dp_req(1, 1), [&](const TokenStreamEvent&) { user_events.fetch_add(1); }).ok());
            CHECK(dp->total_active_requests() == 1);
        } // router destroyed with the request still in flight
        CHECK(shared->stops.load() == 1);
        shared->finish_all();
        CHECK(user_events.load() == 1);
    }
    // eval_prompt_logprobs ties rotate round-robin across replicas.
    {
        DpFixture f(4);
        for (int i = 0; i < 8; ++i) CHECK(f.dp->eval_prompt_logprobs({1, 2, 3}, 5, nullptr).ok());
        for (auto& s : f.shared) CHECK(s->plp_calls.load() == 2);
        CHECK(f.dp->total_active_requests() == 0);
    }
}

void test_dp_router_concurrent_submit_is_balanced() {
    DpFixture f(4);
    constexpr int kThreads = 8, kPer = 16;
    std::vector<std::thread> ts;
    std::atomic<uint64_t> next_id{1};
    for (int t = 0; t < kThreads; ++t) {
        ts.emplace_back([&, t] {
            for (int i = 0; i < kPer; ++i) {
                const uint64_t id = next_id.fetch_add(1);
                CHECK(f.dp->submit(dp_req(id, static_cast<int32_t>(t * 1000 + i * 7)), nullptr).ok());
            }
        });
    }
    for (auto& t : ts) t.join();
    uint32_t lo = ~0u, hi = 0;
    for (size_t i = 0; i < 4; ++i) {
        lo = std::min(lo, f.dp->active_requests(i));
        hi = std::max(hi, f.dp->active_requests(i));
    }
    CHECK(f.dp->total_active_requests() == static_cast<uint64_t>(kThreads * kPer));
    CHECK(hi - lo <= 1);
    for (auto& s : f.shared) s->finish_all();
    CHECK(f.dp->total_active_requests() == 0);
}

void test_dp_router_factory_and_observability() {
    // Validation.
    DpRouterEngine::ReplicaFactory ok_factory = [](const EngineConfig&, std::unique_ptr<Engine>* out) {
        *out = std::make_unique<FakeEngine>(std::make_shared<FakeShared>());
        return Status::Ok();
    };
    std::unique_ptr<DpRouterEngine> dp;
    CHECK(DpRouterEngine::create_with_factory(EngineConfig{}, {0, 0}, ok_factory, &dp).code == ErrorCode::InvalidArgument);
    CHECK(DpRouterEngine::create_with_factory(EngineConfig{}, {-1}, ok_factory, &dp).code == ErrorCode::InvalidArgument);
    CHECK(DpRouterEngine::create_with_factory(EngineConfig{}, {}, ok_factory, &dp).code == ErrorCode::InvalidArgument);
    EngineConfig tp;
    tp.tp_size = 2;
    CHECK(DpRouterEngine::create_with_factory(tp, {0, 1}, ok_factory, &dp).code == ErrorCode::InvalidArgument);
    CHECK(!dp);

    // Per-replica cache dirs / budgets are split; device ids propagate.
    std::mutex mu;
    std::vector<EngineConfig> seen;
    EngineConfig base;
    base.ssd_cache_dir       = "/tmp/armature_dp_base";
    base.ssd_cache_max_bytes = 8ULL << 30;
    base.ram_cache_max_bytes = 8ULL << 30;
    CHECK(DpRouterEngine::create_with_factory(base, {2, 3},
        [&](const EngineConfig& cfg, std::unique_ptr<Engine>* out) {
            { std::lock_guard<std::mutex> lk(mu); seen.push_back(cfg); }
            *out = std::make_unique<FakeEngine>(std::make_shared<FakeShared>());
            return Status::Ok();
        }, &dp).ok());
    CHECK(seen.size() == 2);
    for (const auto& c : seen) {
        CHECK(c.dp_size == 2 && c.ssd_cache_max_bytes == (4ULL << 30) && c.ram_cache_max_bytes == (4ULL << 30));
        CHECK((c.device_id == 2 && c.ssd_cache_dir.size() >= 3 && c.ssd_cache_dir.substr(c.ssd_cache_dir.size() - 3) == "dp0") ||
              (c.device_id == 3 && c.ssd_cache_dir.size() >= 3 && c.ssd_cache_dir.substr(c.ssd_cache_dir.size() - 3) == "dp1"));
    }
    CHECK((dp->device_ids() == std::vector<int32_t>{2, 3}));

    // Observability: merged counters/extra metrics, strided slots, summed seqs, min model len.
    CHECK(dp->start().ok());
    CHECK(dp->family() == "fake" && dp->is_ready());
    const PrometheusSnapshot m = dp->metrics_snapshot();
    CHECK(m.prompt_tokens_total == 6 && m.requests_waiting == 2);
    int dp_gauges = 0;
    for (const auto& e : m.extra_metrics) {
        if (e.name == "hits_total") CHECK(e.int_val == 10);
        if (e.name == "vram_used_bytes") CHECK(e.int_val == 20);
        if (e.name == "arch") CHECK(e.value == 1.0);
        if (e.name == "dp_size") { ++dp_gauges; CHECK(e.int_val == 2); }
    }
    CHECK(dp_gauges == 1);
    const auto slots = dp->slots_status();
    CHECK(slots.size() == 2 && slots[0].id == 3 && slots[1].id == 3 + DpRouterEngine::kSlotReplicaStride);
    const ServerInfo si = dp->server_info();
    CHECK(si.dp_size == 2 && si.max_num_seqs == 32 && si.max_model_len == 1016 && dp->max_model_len() == 1016);
    CHECK(dp->replica_server_info(0).max_model_len == 1016 && dp->replica_server_info(7).max_model_len == ServerInfo{}.max_model_len);
    CHECK(dp->replica_metrics_snapshot(1).prompt_tokens_total == 3 && dp->replica_metrics_snapshot(9).prompt_tokens_total == 0);
    CHECK(dp->health().ready && dp->health().dp_size == 2 && dp->health().waiting_requests == 2);

    // Idempotent stop: each replica is stopped exactly once even with the destructor.
    dp->stop();
    dp->stop();
    CHECK(!dp->is_ready());
    dp.reset();

    // Replica failure rolls back already-built replicas and reports the failing index.
    auto good = std::make_shared<FakeShared>();
    Status st = DpRouterEngine::create_with_factory(EngineConfig{}, {0, 1},
        [&](const EngineConfig& cfg, std::unique_ptr<Engine>* out) {
            if (cfg.device_id == 1) return Status::Err(ErrorCode::OutOfMemory, "boom");
            *out = std::make_unique<FakeEngine>(good);
            return Status::Ok();
        }, &dp);
    CHECK(!st.ok() && st.code == ErrorCode::OutOfMemory && st.message.find("replica 1") != std::string::npos);
    CHECK(!dp && good->stops.load() == 1);

    // Type-erased factory overload.
    std::unique_ptr<Engine> eng;
    CHECK(create_dp_engine(EngineConfig{}, {0, 1}, ok_factory, &eng).ok() && eng != nullptr);
    CHECK(eng->server_info().dp_size == 2);
}

// ---------------------------------------------------------------------------------------------------
// SsdStore: Strided16K checksum, striped tail reads, extended ring metadata, zero-copy reads
// ---------------------------------------------------------------------------------------------------
void fill_pattern(uint8_t* p, uint64_t n, uint64_t seed) {
    uint64_t x = seed * 0x9E3779B97F4A7C15ULL + 1ULL; // xorshift64, never 0 for the seeds used here
    for (uint64_t i = 0; i < n; ++i) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        p[i] = static_cast<uint8_t>(x >> 24);
    }
}

void make_big_snap(RecurrentStateSnapshot* s, const Hash256& fp, const std::string& fam, uint32_t plen,
                   const char* key, uint64_t bytes, uint64_t seed) {
    s->entry_hash     = blake3_hash(key, std::strlen(key));
    s->build_fp       = fp;
    s->prompt_len     = plen;
    s->model_family   = fam;
    s->layout_version = 1;
    s->num_sections   = 1;
    s->sections[0]    = SnapshotSectionDesc{snapshot_tag('B', 'I', 'G', '1'), 0, 0, bytes};
    CHECK(AlignedBuffer::allocate(bytes, &s->payload).ok());
    fill_pattern(s->payload.ptr, bytes, seed);
}

void xor_file_byte(const std::string& path, uint64_t off, uint8_t mask) {
    std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
    CHECK(f.good());
    f.seekg(static_cast<std::streamoff>(off));
    char c = 0;
    f.read(&c, 1);
    CHECK(f.good());
    c = static_cast<char>(static_cast<unsigned char>(c) ^ mask);
    f.seekp(static_cast<std::streamoff>(off));
    f.write(&c, 1);
    CHECK(f.good());
}

void set_file_byte(const std::string& path, uint64_t off, uint8_t value) {
    std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
    CHECK(f.good());
    f.seekp(static_cast<std::streamoff>(off));
    const char c = static_cast<char>(value);
    f.write(&c, 1);
    CHECK(f.good());
}

constexpr uint64_t kTailPaddingOff = offsetof(SsdLeafTailHeaderV2, padding);
constexpr uint64_t kTailTagOff     = offsetof(SsdLeafTailHeaderV2, reserved_u32);
constexpr uint64_t kPagePaddingOff = offsetof(SsdGlobalPageHeader, padding);

void test_ssd_checksum_function() {
    std::vector<uint8_t> buf(64 * 1024);
    fill_pattern(buf.data(), buf.size(), 7);
    // <= 16 KiB: Strided16K degenerates to the full hash.
    CHECK(ssd_payload_checksum(buf.data(), kSsdFileAlign, SsdChecksumMode::Full) ==
          ssd_payload_checksum(buf.data(), kSsdFileAlign, SsdChecksumMode::Strided16K));
    CHECK(ssd_payload_checksum(buf.data(), buf.size(), SsdChecksumMode::Full) !=
          ssd_payload_checksum(buf.data(), buf.size(), SsdChecksumMode::Strided16K));
    CHECK(ssd_payload_checksum(buf.data(), buf.size(), SsdChecksumMode::Full) == blake3_hash(buf.data(), buf.size()));
    // Strided covers the first 256 B of every 16 KiB page.
    const Hash256 base = ssd_payload_checksum(buf.data(), buf.size(), SsdChecksumMode::Strided16K);
    for (uint64_t page = 0; page < 4; ++page) {
        uint8_t& b = buf[static_cast<size_t>(page * kSsdFileAlign + 255)];
        b = static_cast<uint8_t>(b ^ 0x5Au);
        CHECK(ssd_payload_checksum(buf.data(), buf.size(), SsdChecksumMode::Strided16K) != base);
        b = static_cast<uint8_t>(b ^ 0x5Au);
        CHECK(ssd_payload_checksum(buf.data(), buf.size(), SsdChecksumMode::Strided16K) == base);
    }
    // The length is part of the strided hash.
    CHECK(ssd_payload_checksum(buf.data(), buf.size() - kSsdFileAlign, SsdChecksumMode::Strided16K) != base);
}

void test_ssd_strided_mode_on_disk() {
    const std::string dir = fresh_dir("armature_test_ssd_strided");
    const Hash256 fp = blake3_hash("fp-strided", 10);
    const KVPoolGeometry geom = small_geom();
    const SsdStoreIdentity ident{"fam_strided", 1};
    constexpr uint64_t kBytes = 4 * kSsdFileAlign;

    RecurrentStateSnapshot full_a, str_b, str_c, str_d, full_e, str_f;
    make_big_snap(&full_a, fp, "fam_strided", 10, "s_full_a", kBytes, 1);
    make_big_snap(&str_b,  fp, "fam_strided", 20, "s_str_b",  kBytes, 2);
    make_big_snap(&str_c,  fp, "fam_strided", 30, "s_str_c",  kBytes, 3);
    make_big_snap(&str_d,  fp, "fam_strided", 40, "s_str_d",  kBytes, 4);
    make_big_snap(&full_e, fp, "fam_strided", 50, "s_full_e", kBytes, 5);
    make_big_snap(&str_f,  fp, "fam_strided", 60, "s_str_f",  kBytes, 6);
    {
        SsdStore s;
        CHECK(s.checksum_mode() == SsdChecksumMode::Full); // default: legacy-compatible
        CHECK(s.open(dir, 64ULL * 1024 * 1024, fp, geom, ident, 2).ok());
        CHECK(s.write_leaf_snapshot(full_a).ok());
        s.set_checksum_mode(SsdChecksumMode::Strided16K);
        CHECK(s.checksum_mode() == SsdChecksumMode::Strided16K);
        CHECK(s.write_leaf_snapshot(str_b).ok());
        CHECK(s.write_leaf_snapshot(str_c).ok());
        CHECK(s.write_leaf_snapshot(str_d).ok());
        CHECK(s.write_leaf_snapshot(str_f).ok());
        s.set_checksum_mode(SsdChecksumMode::Full);
        CHECK(s.write_leaf_snapshot(full_e).ok());
        s.close();
    }
    const auto path_of = [&](const RecurrentStateSnapshot& r) { return dir + "/" + hash_to_hex(r.entry_hash) + ".idt"; };

    // Sampled-region corruption: rejected in both modes.
    xor_file_byte(path_of(str_b), kSsdFileAlign + 2 * kSsdFileAlign + 17, 0x40);   // page 2, byte 17
    xor_file_byte(path_of(full_a), kSsdFileAlign + 3 * kSsdFileAlign + 200, 0x01); // page 3, byte 200
    // Unsampled byte: Full rejects it, Strided16K by design samples only 256 B / page.
    xor_file_byte(path_of(full_e), kSsdFileAlign + kSsdFileAlign + 300, 0x01);
    xor_file_byte(path_of(str_c), kSsdFileAlign + kSsdFileAlign + 300, 0x01);
    // Mode flip Strided -> Full tag and unknown tag value: never silently accepted.
    set_file_byte(path_of(str_d), kTailTagOff, 0x02);
    set_file_byte(path_of(str_f), kTailTagOff, 0x09);

    SsdStore s;
    CHECK(s.open(dir, 64ULL * 1024 * 1024, fp, geom, ident, 2).ok());
    // Restart index: str_f (unknown tag) is skipped; everything else is advertised, strided tails included.
    CHECK((s.tail_prompt_lengths() == std::vector<uint32_t>{10, 20, 30, 40, 50}));
    RecurrentStateSnapshot out;
    CHECK(!s.read_leaf_snapshot(str_b.entry_hash, &out).ok());
    CHECK(!s.read_leaf_snapshot(full_a.entry_hash, &out).ok());
    CHECK(!s.read_leaf_snapshot(full_e.entry_hash, &out).ok());
    CHECK(!s.read_leaf_snapshot(str_d.entry_hash, &out).ok());
    CHECK(!s.read_leaf_snapshot(str_f.entry_hash, &out).ok());
    CHECK(s.read_leaf_snapshot(str_c.entry_hash, &out).ok()); // documented strided blind spot
    s.close();

    // Pristine strided files verify (written under a Strided16K store, read by a Full-default store).
    const std::string pdir = fresh_dir("armature_test_ssd_strided_ok");
    SsdStore w;
    CHECK(w.open(pdir, 64ULL * 1024 * 1024, fp, geom, ident, 1).ok());
    w.set_checksum_mode(SsdChecksumMode::Strided16K);
    RecurrentStateSnapshot g;
    make_big_snap(&g, fp, "fam_strided", 77, "s_ok", kBytes, 9);
    CHECK(w.write_leaf_snapshot(g).ok());
    w.close();
    SsdStore r;
    CHECK(r.open(pdir, 64ULL * 1024 * 1024, fp, geom, ident, 1).ok());
    CHECK(r.checksum_mode() == SsdChecksumMode::Full);
    CHECK((r.tail_prompt_lengths() == std::vector<uint32_t>{77}));
    CHECK(r.read_leaf_snapshot(g.entry_hash, &out).ok());
    CHECK(out.payload.size == kBytes && std::memcmp(out.payload.ptr, g.payload.ptr, kBytes) == 0);
    r.close();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::remove_all(pdir, ec);
}

void test_ssd_strided_pages() {
    const std::string dir = fresh_dir("armature_test_ssd_strided_pages");
    const Hash256 fp = blake3_hash("fp-spages", 9);
    const KVPoolGeometry geom = small_geom();
    constexpr uint64_t kBytes = 3 * kSsdFileAlign;
    AlignedBuffer src, dst;
    CHECK(AlignedBuffer::allocate(kBytes, &src).ok());
    CHECK(AlignedBuffer::allocate(kBytes, &dst).ok());
    fill_pattern(src.ptr, kBytes, 11);
    const Hash256 hs = blake3_hash("page-s", 6), hf = blake3_hash("page-f", 6), hu = blake3_hash("page-u", 6);

    SsdStore s;
    CHECK(s.open(dir, 64ULL * 1024 * 1024, fp, geom, SsdStoreIdentity{"fam_pages", 1}, 2).ok());
    s.set_checksum_mode(SsdChecksumMode::Strided16K);
    CHECK(s.write_page(hs, src.ptr, kBytes).ok());
    CHECK(s.write_page(hu, src.ptr, kBytes).ok());
    s.set_checksum_mode(SsdChecksumMode::Full);
    CHECK(s.write_page(hf, src.ptr, kBytes).ok());

    for (const Hash256* h : {&hs, &hf, &hu}) {
        std::memset(dst.ptr, 0, kBytes);
        CHECK(s.read_page(*h, dst.ptr, kBytes).ok());
        CHECK(std::memcmp(dst.ptr, src.ptr, kBytes) == 0);
    }
    const std::string ps = dir + "/" + hash_to_hex(hs) + ".ips";
    const std::string pf = dir + "/" + hash_to_hex(hf) + ".ips";
    const std::string pu = dir + "/" + hash_to_hex(hu) + ".ips";
    xor_file_byte(ps, kSsdFileAlign + kSsdFileAlign + 5, 0x10);       // sampled byte
    xor_file_byte(pf, kSsdFileAlign + kSsdFileAlign + 300, 0x10);     // Full catches unsampled bytes too
    set_file_byte(pu, kPagePaddingOff + 32, 0x07);                    // unknown mode byte
    CHECK(!s.read_page(hs, dst.ptr, kBytes).ok());
    CHECK(!s.read_page(hf, dst.ptr, kBytes).ok());
    CHECK(!s.read_page(hu, dst.ptr, kBytes).ok());
    // Swapping the stored mode of an intact Full page must fail verification (payload > 16 KiB).
    const Hash256 hw = blake3_hash("page-w", 6);
    CHECK(s.write_page(hw, src.ptr, kBytes).ok());
    CHECK(s.read_page(hw, dst.ptr, kBytes).ok());
    set_file_byte(dir + "/" + hash_to_hex(hw) + ".ips", kPagePaddingOff + 32, 0x01);
    CHECK(!s.read_page(hw, dst.ptr, kBytes).ok());
    s.close();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

void test_ssd_striped_tail_reads() {
    const std::string dir = fresh_dir("armature_test_ssd_striped");
    const Hash256 fp = blake3_hash("fp-striped", 10);
    const KVPoolGeometry geom = small_geom();
    const SsdStoreIdentity ident{"fam_striped", 1};
    constexpr uint64_t kMiB = 1024ULL * 1024ULL;
    const uint64_t sizes[] = {
        4 * kMiB - kSsdFileAlign,         // just below the striping threshold
        4 * kMiB,                         // exactly at it
        4 * kMiB + kSsdFileAlign,         // one page over
        4 * kMiB + 5 * kSsdFileAlign,     // odd page count
        9 * kMiB + 3 * kSsdFileAlign,     // multiple uneven stripes
    };
    for (const uint32_t io_threads : {1u, 2u, 4u, 7u}) {
        for (const SsdChecksumMode mode : {SsdChecksumMode::Full, SsdChecksumMode::Strided16K}) {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
            SsdStore s;
            CHECK(s.open(dir, 256ULL * kMiB, fp, geom, ident, io_threads).ok());
            s.set_checksum_mode(mode);
            uint32_t plen = 1;
            for (const uint64_t bytes : sizes) {
                RecurrentStateSnapshot snap;
                const std::string key = "stripe_" + std::to_string(bytes) + "_" + std::to_string(io_threads);
                make_big_snap(&snap, fp, "fam_striped", plen++, key.c_str(), bytes, bytes / kSsdFileAlign + io_threads);
                CHECK(s.write_leaf_snapshot(snap).ok());

                RecurrentStateSnapshot out;
                CHECK(s.read_leaf_snapshot(snap.entry_hash, &out).ok());
                CHECK(out.payload.size == bytes && std::memcmp(out.payload.ptr, snap.payload.ptr, bytes) == 0);

                // Zero-copy read into a caller-owned buffer (exact capacity), then a too-small one.
                AlignedBuffer dst;
                CHECK(AlignedBuffer::allocate(bytes, &dst).ok());
                std::memset(dst.ptr, 0xEE, bytes);
                RecurrentStateSnapshot meta;
                uint64_t got = 0;
                CHECK(s.read_leaf_snapshot_into(snap.entry_hash, dst.ptr, bytes, &meta, &got).ok());
                CHECK(got == bytes && meta.prompt_len == snap.prompt_len && !meta.payload.valid());
                CHECK(std::memcmp(dst.ptr, snap.payload.ptr, bytes) == 0);
                CHECK(!s.read_leaf_snapshot_into(snap.entry_hash, dst.ptr, bytes - kSsdFileAlign, &meta, &got).ok());
                CHECK(!s.read_leaf_snapshot_into(snap.entry_hash, dst.ptr + 1, bytes, &meta, &got).ok()); // misaligned

                // Same read issued from inside a read-pool job must not deadlock (no nested striping).
                std::atomic<bool> job_ok{false};
                s.enqueue_priority_read([&] {
                    RecurrentStateSnapshot inner;
                    job_ok.store(s.read_leaf_snapshot(snap.entry_hash, &inner).ok() &&
                                 inner.payload.size == bytes &&
                                 std::memcmp(inner.payload.ptr, snap.payload.ptr, bytes) == 0);
                });
                s.flush_pending();
                CHECK(job_ok.load());
            }
            s.close();
        }
    }
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

void test_ssd_striped_read_detects_corruption() {
    const std::string dir = fresh_dir("armature_test_ssd_striped_bad");
    const Hash256 fp = blake3_hash("fp-striped-bad", 14);
    const KVPoolGeometry geom = small_geom();
    constexpr uint64_t kBytes = 6ULL * 1024 * 1024 + 7 * kSsdFileAlign;
    SsdStore s;
    CHECK(s.open(dir, 128ULL * 1024 * 1024, fp, geom, SsdStoreIdentity{"fam_sb", 1}, 4).ok());
    RecurrentStateSnapshot snap;
    make_big_snap(&snap, fp, "fam_sb", 5, "sb", kBytes, 21);
    CHECK(s.write_leaf_snapshot(snap).ok());
    RecurrentStateSnapshot out;
    CHECK(s.read_leaf_snapshot(snap.entry_hash, &out).ok());
    // Corrupt the very last page (served by the final, shortest stripe) and a mid-file byte.
    const std::string path = dir + "/" + hash_to_hex(snap.entry_hash) + ".idt";
    xor_file_byte(path, kSsdFileAlign + kBytes - 1, 0x80);
    CHECK(!s.read_leaf_snapshot(snap.entry_hash, &out).ok());
    xor_file_byte(path, kSsdFileAlign + kBytes - 1, 0x80); // restore
    CHECK(s.read_leaf_snapshot(snap.entry_hash, &out).ok());
    xor_file_byte(path, kSsdFileAlign + 3 * 1024 * 1024 + 11, 0x02);
    CHECK(!s.read_leaf_snapshot(snap.entry_hash, &out).ok());
    // Truncation: header payload_bytes no longer matches fstat => rejected before any big allocation.
    std::filesystem::resize_file(path, kSsdFileAlign + kBytes - kSsdFileAlign);
    CHECK(!s.read_leaf_snapshot(snap.entry_hash, &out).ok());
    s.close();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

void test_ssd_ring_metadata_roundtrip() {
    const std::string dir = fresh_dir("armature_test_ssd_ring_meta");
    const Hash256 fp = blake3_hash("fp-ring", 7);
    const KVPoolGeometry geom = small_geom();
    const SsdStoreIdentity ident{"fam_ring", 1};
    RecurrentStateSnapshot with_meta, legacy;
    fill_snap(&with_meta, fp, "fam_ring", 300, "ring_meta", 0x5A);
    fill_snap(&legacy, fp, "fam_ring", 301, "ring_legacy", 0xA5);
    with_meta.ring.swa_rows        = 1040;
    with_meta.ring.draft_ctx_rows  = 2112;
    with_meta.ring.kv_dtype        = static_cast<uint8_t>(KVDtype::Q8_B32);
    with_meta.ring.has_draft_state = 0x03; // bitmask, not a bool
    {
        SsdStore s;
        CHECK(s.open(dir, 64ULL * 1024 * 1024, fp, geom, ident, 2).ok());
        CHECK(s.write_leaf_snapshot(with_meta).ok());
        CHECK(s.write_leaf_snapshot(legacy).ok());
        s.close();
    }
    SsdStore s;
    CHECK(s.open(dir, 64ULL * 1024 * 1024, fp, geom, ident, 2).ok());
    RecurrentStateSnapshot out;
    CHECK(s.read_leaf_snapshot(with_meta.entry_hash, &out).ok());
    CHECK(out.ring.swa_rows == 1040 && out.ring.draft_ctx_rows == 2112);
    CHECK(out.ring.kv_dtype == static_cast<uint8_t>(KVDtype::Q8_B32) && out.ring.has_draft_state == 0x03);
    AlignedBuffer dst;
    CHECK(AlignedBuffer::allocate(kSsdFileAlign, &dst).ok());
    RecurrentStateSnapshot meta;
    CHECK(s.read_leaf_snapshot_into(with_meta.entry_hash, dst.ptr, kSsdFileAlign, &meta).ok());
    CHECK(meta.ring.swa_rows == 1040 && meta.ring.has_draft_state == 0x03 && dst.ptr[0] == 0x5A);

    // Default / legacy snapshots read back all-zero metadata.
    CHECK(s.read_leaf_snapshot(legacy.entry_hash, &out).ok());
    CHECK(out.ring.swa_rows == 0 && out.ring.draft_ctx_rows == 0 && out.ring.kv_dtype == 0 &&
          out.ring.has_draft_state == 0);
    // A file whose reserved ring bytes are zero (written by a pre-extension build) behaves identically.
    const std::string path = dir + "/" + hash_to_hex(with_meta.entry_hash) + ".idt";
    for (uint64_t i = 0; i < 16; ++i) set_file_byte(path, kTailPaddingOff + 64 + i, 0);
    CHECK(s.read_leaf_snapshot(with_meta.entry_hash, &out).ok());
    CHECK(out.ring.swa_rows == 0 && out.ring.draft_ctx_rows == 0 && out.ring.has_draft_state == 0);
    CHECK(out.payload.ptr[0] == 0x5A && out.prompt_len == 300);
    s.close();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

void test_ssd_read_leaf_snapshot_into_validation_and_miss() {
    const std::string dir = fresh_dir("armature_test_ssd_into_validation");
    const Hash256 fp = blake3_hash("fp-into-val", 10);
    const KVPoolGeometry geom = small_geom();
    const SsdStoreIdentity ident{"fam_into_val", 1};
    SsdStore s;
    CHECK(s.open(dir, 64ULL * 1024 * 1024, fp, geom, ident, 2).ok());

    RecurrentStateSnapshot meta;
    uint64_t got = 0;

    // Null destination buffer: rejected before any I/O.
    CHECK(!s.read_leaf_snapshot_into(Hash256{}, nullptr, kSsdFileAlign, &meta, &got).ok());

    // Misaligned destination pointer: rejected before any I/O.
    AlignedBuffer dst;
    CHECK(AlignedBuffer::allocate(kSsdFileAlign, &dst).ok());
    CHECK(!s.read_leaf_snapshot_into(Hash256{}, dst.ptr + 1, kSsdFileAlign, &meta, &got).ok());

    // Null out_meta: rejected by the shared core before any I/O.
    CHECK(!s.read_leaf_snapshot_into(Hash256{}, dst.ptr, kSsdFileAlign, nullptr, &got).ok());

    // Undersized capacity for the persisted payload: rejected before the payload read.
    RecurrentStateSnapshot snap;
    fill_snap(&snap, fp, "fam_into_val", 64, "into_val_a", 0x77);
    CHECK(s.write_leaf_snapshot(snap).ok());
    CHECK(!s.read_leaf_snapshot_into(snap.entry_hash, dst.ptr, kSsdFileAlign - 1, &meta, &got).ok());

    // Unknown entry_hash: clean miss (error status, out_payload_bytes zeroed, no crash).
    const Hash256 unknown = blake3_hash("into_val_missing", 17);
    got = 0xDEAD;
    CHECK(!s.read_leaf_snapshot_into(unknown, dst.ptr, kSsdFileAlign, &meta, &got).ok());
    CHECK(got == 0);

    // The store is still fully functional after all the rejected calls.
    CHECK(s.read_leaf_snapshot_into(snap.entry_hash, dst.ptr, kSsdFileAlign, &meta, &got).ok());
    CHECK(got == kSsdFileAlign && meta.prompt_len == 64 && dst.ptr[0] == 0x77);
    s.close();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

} // namespace

int main() {
    test_align_resume();
    test_radix_prefix_tree_pages_and_leaves();
    test_radix_prefix_tree_refs_and_tiers();
    test_radix_prefix_tree_with_ssd();
    test_scheduler_lifecycle_simple();
    test_scheduler_prefix_hit_stop_and_cancel();
    test_scheduler_chunk_shaping();
    test_scheduler_deferred_snapshot();
    test_ssd_tail_index_and_restart();
    test_ssd_batch_reads_and_modes();
    test_ssd_async_writes_claims_and_close();
    test_ssd_checksum_function();
    test_ssd_strided_mode_on_disk();
    test_ssd_strided_pages();
    test_ssd_striped_tail_reads();
    test_ssd_striped_read_detects_corruption();
    test_ssd_ring_metadata_roundtrip();
    test_ssd_read_leaf_snapshot_into_validation_and_miss();
    test_dp_router_balance_and_lifetime();
    test_dp_router_concurrent_submit_is_balanced();
    test_dp_router_factory_and_observability();
    std::printf("test_cache_production: ALL PASS\n");
    return 0;
}
