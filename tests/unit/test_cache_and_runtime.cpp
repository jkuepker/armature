// tests/unit/test_cache_and_runtime.cpp — Unit tests for armature_cache and armature_runtime.

#include "armature/cache.hpp"
#include "armature/dp_router.hpp"
#include "armature/registry.hpp"
#include "reference_engine.hpp"
#include "reference_engine.cpp"

#include "../test_check.hpp"
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <vector>

using namespace armature;
using namespace armature::cache;

namespace {

void test_geometry_and_aligned_buffer() {
    KVGeometrySpec spec;
    spec.num_full_layers = 10;
    spec.num_kv_heads    = 4;
    spec.head_dim        = 128;

    KVPoolGeometry geom;
    CHECK(KVPoolGeometry::compute(spec, KVDtype::BF16, 256, &geom).ok());
    CHECK(geom.layer_token_bytes == 2ULL * 4 * 128 * 2);
    CHECK(geom.token_bytes == geom.layer_token_bytes * 10);
    CHECK(geom.page_bytes == geom.token_bytes * 256);
    CHECK((geom.page_disk_bytes % kSsdFileAlign) == 0);

    AlignedBuffer buf;
    CHECK(AlignedBuffer::allocate(65536, &buf).ok());
    CHECK(buf.valid());
    CHECK((reinterpret_cast<uintptr_t>(buf.ptr) % kSsdFileAlign) == 0);
    buf.reset();
    CHECK(!buf.valid());
}

void test_radix_tree() {
    RadixTree tree(4);
    std::vector<int32_t> p1 = {1, 2, 3, 4, 5, 6, 7, 8};
    std::vector<int32_t> p2 = {1, 2, 3, 4, 9, 10, 11, 12};

    tree.insert_pages(p1.data(), p1.size(), {10, 11});
    tree.insert_pages(p2.data(), p2.size(), {10, 12});
    CHECK(tree.node_count() == 3);

    auto m = tree.match_prefix(p2.data(), p2.size());
    CHECK(m.matched_pages == 2);
    CHECK(m.page_ids[0] == 10 && m.page_ids[1] == 12);

    // Pin leaf 11; LRU eviction must pick unpinned leaf 12.
    tree.pin_pages({11});
    int32_t evicted = tree.evict_lru_page();
    CHECK(evicted == 12);
    // Remaining leaf 11 is pinned -> cannot evict.
    CHECK(tree.evict_lru_page() == -1);
    tree.unpin_pages({11});
    CHECK(tree.evict_lru_page() == 11);
    CHECK(tree.evict_lru_page() == 10);
    CHECK(tree.node_count() == 0);
}

void test_scheduler() {
    SchedulerConfig cfg;
    cfg.max_num_seqs  = 2;
    cfg.prefill_chunk = 128;
    cfg.busy_chunk    = 64;
    cfg.max_model_len = 1024;

    Scheduler sched(cfg);
    uint32_t s0 = 99, s1 = 99, s2 = 99;
    CHECK(sched.admit(1, 200, 0, 32, &s0).ok());
    CHECK(sched.admit(2, 100, 0, 32, &s1).ok());
    CHECK(sched.admit(3, 50, 0, 32, &s2).code == ErrorCode::Busy);

    auto p = sched.next_step();
    CHECK(p.decode_slots.empty());
    CHECK(p.prefill_slot == static_cast<int32_t>(s0));
    CHECK(p.prefill_tokens == 128);

    sched.advance_prefill(s0, 128);
    sched.advance_prefill(s0, 72);
    // Now s0 is decoding -> s1 prefill uses busy_chunk (64).
    p = sched.next_step();
    CHECK(p.decode_slots.size() == 1 && p.decode_slots[0] == s0);
    CHECK(p.prefill_slot == static_cast<int32_t>(s1));
    CHECK(p.prefill_tokens == 64);

    sched.finish(s0);
    sched.finish(s1);
    CHECK(sched.running_count() == 0);
}

void test_suffix_and_adaptive_spec() {
    auto sam = SuffixAutomaton::create(3, 8, 8, 4);
    std::vector<int32_t> seq = {10, 20, 30, 40, 50, 60, 10, 20, 30};
    sam->ingest(seq.data(), seq.size());
    int32_t drafts[8] = {};
    uint32_t k = sam->propose(drafts, 4);
    CHECK(k >= 3);
    CHECK(drafts[0] == 40 && drafts[1] == 50 && drafts[2] == 60);

    AdaptiveSpecState st;
    st.update(1, 10.0);
    st.update(4, 13.0);
    SpecConfig scfg;
    scfg.adaptive_cut = true;
    float cut = st.recommended_cut(scfg);
    CHECK(cut >= 0.30f && cut <= 0.80f);
}

void test_ssd_store_roundtrip_and_checksum() {
    const std::string dir = (std::filesystem::temp_directory_path() / "armature_test_ssd_unit").string();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    KVGeometrySpec spec{4, 2, 64, 0, 0, 0, 0};
    KVPoolGeometry geom;
    CHECK(KVPoolGeometry::compute(spec, KVDtype::BF16, 64, &geom).ok());

    const Hash256 build_fp = blake3_hash("build_v1", 8);
    SsdStore store;
    CHECK(store.open(dir, 10ULL * 1024 * 1024, build_fp, geom, {"custom_gpu_model", 1}).ok());

    AlignedBuffer wbuf, rbuf;
    CHECK(AlignedBuffer::allocate(kSsdFileAlign * 2, &wbuf).ok());
    CHECK(AlignedBuffer::allocate(kSsdFileAlign * 2, &rbuf).ok());
    for (uint64_t i = 0; i < wbuf.size; ++i) {
        wbuf.ptr[i] = static_cast<uint8_t>((i * 131u + 7u) & 0xFFu);
    }

    const Hash256 key = blake3_hash("page_key_1", 10);
    CHECK(store.write_page(key, wbuf.ptr, wbuf.size).ok());
    CHECK(store.has_page(key));
    CHECK(store.read_page(key, rbuf.ptr, rbuf.size).ok());
    CHECK(std::memcmp(wbuf.ptr, rbuf.ptr, wbuf.size) == 0);

    // Leaf snapshot round-trip
    RecurrentStateSnapshot snap;
    snap.entry_hash     = blake3_hash("leaf_1", 6);
    snap.build_fp       = build_fp;
    snap.prompt_len     = 64;
    snap.model_family   = "custom_gpu_model";
    snap.layout_version = 1;
    snap.num_sections   = 1;
    snap.sections[0]    = SnapshotSectionDesc{snapshot_tag('G', 'D', 'N', '0'), 0, 0, kSsdFileAlign};
    CHECK(AlignedBuffer::allocate(kSsdFileAlign, &snap.payload).ok());
    std::memset(snap.payload.ptr, 0x5A, kSsdFileAlign);
    CHECK(store.write_leaf_snapshot(snap).ok());
    CHECK(store.has_leaf_snapshot(snap.entry_hash));

    RecurrentStateSnapshot snap_out;
    CHECK(store.read_leaf_snapshot(snap.entry_hash, &snap_out).ok());
    CHECK(snap_out.prompt_len == 64);
    CHECK(snap_out.num_sections == 1);
    CHECK(std::memcmp(snap_out.payload.ptr, snap.payload.ptr, kSsdFileAlign) == 0);

    store.close();
    std::filesystem::remove_all(dir, ec);
}

void test_dp_router_and_registry() {
    example::ReferenceTokenizer tok;
    std::unique_ptr<DpRouterEngine> dp;
    Status st = DpRouterEngine::create_with_factory(
        EngineConfig{},
        {0, 1},
        [&](const EngineConfig& cfg, std::unique_ptr<Engine>* out) {
            example::ReferenceEngineOptions opts;
            opts.model_id = "dp-ref-" + std::to_string(cfg.device_id);
            opts.metric_prefix = "refdp";
            *out = std::make_unique<example::ReferenceEngine>(tok, opts);
            return Status::Ok();
        },
        &dp);
    CHECK(st.ok());
    CHECK(dp->start().ok());
    CHECK(dp->is_ready());
    CHECK(dp->dp_size() == 2);
    CHECK(dp->server_info().dp_size == 2);

    GenerationRequest req;
    req.request_id    = 42;
    req.prompt_tokens = {65, 66, 67, 68};
    req.sampling.max_tokens = 8;
    bool finished = false;
    CHECK(dp->submit(req, [&](const TokenStreamEvent& ev) {
        if (ev.finish_reason != FinishReason::None) finished = true;
    }).ok());
    CHECK(finished);
    CHECK(dp->total_active_requests() == 0);

    auto snap = dp->metrics_snapshot();
    CHECK(snap.prompt_tokens_total == 4);
    CHECK(snap.generation_tokens_total == 8);
    dp->stop();
}

} // namespace

int main() {
    test_geometry_and_aligned_buffer();
    test_radix_tree();
    test_scheduler();
    test_suffix_and_adaptive_spec();
    test_ssd_store_roundtrip_and_checksum();
    test_dp_router_and_registry();
    std::printf("test_cache_and_runtime: ALL PASS\n");
    return 0;
}
