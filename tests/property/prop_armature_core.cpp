// tests/property/prop_armature_core.cpp — Deterministic-seed randomized property tests
// covering RadixTree, Scheduler, SuffixAutomaton, SsdStore corruption/eviction,
// DpRouterEngine load/accounting, and PrometheusSnapshot invariants.

#include "armature/cache.hpp"
#include "armature/dp_router.hpp"
#include "armature/server.hpp"
#include "armature/tokenizer.hpp"
#include "reference_engine.hpp"
#include "reference_engine.cpp"
#include "tokenizer/tokenizer_internal.hpp"

#include "../test_check.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <set>
#include <vector>

using namespace armature;
using namespace armature::cache;

namespace {

void prop_radix_pin_and_eviction(std::mt19937_64& rng) {
    RadixTree tree(4);
    int32_t next_pid = 1;
    std::set<int32_t> pinned;

    for (int trial = 0; trial < 200; ++trial) {
        const size_t pages = 1 + (rng() % 4);
        std::vector<int32_t> toks(pages * 4);
        for (auto& t : toks) t = static_cast<int32_t>(rng() % 3); // high prefix overlap

        auto before = tree.match_prefix(toks.data(), toks.size());
        std::vector<int32_t> pids = before.page_ids;
        while (pids.size() < pages) pids.push_back(next_pid++);
        tree.insert_pages(toks.data(), toks.size(), pids);

        auto after = tree.match_prefix(toks.data(), toks.size());
        CHECK(after.matched_pages == pages);
        CHECK(after.page_ids == pids);

        if ((rng() % 3) == 0) {
            tree.pin_pages({pids.back()});
            pinned.insert(pids.back());
        }
        if ((rng() % 2) == 0) {
            int32_t ev = tree.evict_lru_page();
            if (ev >= 0) {
                CHECK(pinned.count(ev) == 0);
            }
        }
        if (!pinned.empty() && (rng() % 4) == 0) {
            int32_t p = *pinned.begin();
            tree.unpin_pages({p});
            pinned.erase(p);
        }
    }
}

void prop_scheduler_progress(std::mt19937_64& rng) {
    for (int trial = 0; trial < 100; ++trial) {
        SchedulerConfig cfg;
        cfg.max_num_seqs  = 1 + static_cast<uint32_t>(rng() % 8);
        cfg.prefill_chunk = 32 + static_cast<uint32_t>(rng() % 128);
        cfg.busy_chunk    = 16 + static_cast<uint32_t>(rng() % cfg.prefill_chunk);
        cfg.max_model_len = 2048;

        Scheduler sched(cfg);
        uint32_t admitted = 0;
        const uint32_t target = cfg.max_num_seqs + 2;
        for (uint32_t i = 0; i < target; ++i) {
            uint32_t slot = 0;
            const uint32_t plen = 1 + static_cast<uint32_t>(rng() % 512);
            const uint32_t cached = static_cast<uint32_t>(rng() % plen);
            Status st = sched.admit(i + 1, plen, cached, 4, &slot);
            if (admitted < cfg.max_num_seqs) {
                CHECK(st.ok());
                CHECK(sched.slot_active(slot));
                admitted++;
            } else {
                CHECK(st.code == ErrorCode::Busy);
            }
        }

        int guard = 0;
        while (sched.running_count() > 0) {
            CHECK(++guard < 5000);
            auto step = sched.next_step();
            if (step.prefill_slot >= 0) {
                const uint32_t cap = step.decode_slots.empty() ? cfg.prefill_chunk : cfg.busy_chunk;
                CHECK(step.prefill_tokens > 0 && step.prefill_tokens <= cap);
                sched.advance_prefill(static_cast<uint32_t>(step.prefill_slot), step.prefill_tokens);
            }
            for (uint32_t s : step.decode_slots) {
                sched.advance_decode(s, 1);
            }
            for (const auto& r : sched.active_requests()) {
                if (!r.is_prefilling && r.decoded_count >= r.max_tokens) {
                    sched.finish(r.slot_id);
                }
            }
        }
        CHECK(sched.running_count() == 0);
    }
}

void prop_suffix_proposals_exist_in_history(std::mt19937_64& rng) {
    for (int trial = 0; trial < 100; ++trial) {
        const uint32_t min_n = 2 + static_cast<uint32_t>(rng() % 4);
        auto sam = SuffixAutomaton::create(min_n, min_n + 4, 8, 2);
        std::vector<int32_t> hist;
        for (int i = 0; i < 64; ++i) {
            int32_t tok = static_cast<int32_t>(rng() % 4);
            hist.push_back(tok);
            sam->ingest(&tok, 1);
            int32_t draft[8] = {};
            uint32_t k = sam->propose(draft, 6);
            if (k > 0) {
                // Verify (suffix of len min_n + draft[0..k)) occurs earlier in hist!
                CHECK(hist.size() >= min_n);
                bool found = false;
                for (size_t pos = 0; pos + min_n + k <= hist.size(); ++pos) {
                    bool ok = true;
                    for (uint32_t j = 0; j < min_n; ++j) {
                        if (hist[pos + j] != hist[hist.size() - min_n + j]) { ok = false; break; }
                    }
                    if (!ok) continue;
                    for (uint32_t j = 0; j < k; ++j) {
                        if (hist[pos + min_n + j] != draft[j]) { ok = false; break; }
                    }
                    if (ok) { found = true; break; }
                }
                CHECK(found);
            }
        }
    }
}

void prop_ssd_bitflip_rejected(std::mt19937_64& rng) {
    const std::string dir = (std::filesystem::temp_directory_path() / "armature_prop_ssd").string();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    KVGeometrySpec spec{2, 2, 64, 0, 0, 0, 0};
    KVPoolGeometry geom;
    CHECK(KVPoolGeometry::compute(spec, KVDtype::BF16, 32, &geom).ok());
    const Hash256 fp = blake3_hash("prop_fp", 7);

    SsdStore store;
    CHECK(store.open(dir, 1024ULL * 1024, fp, geom, {"prop_family", 1}).ok());

    AlignedBuffer wbuf, rbuf;
    CHECK(AlignedBuffer::allocate(kSsdFileAlign, &wbuf).ok());
    CHECK(AlignedBuffer::allocate(kSsdFileAlign, &rbuf).ok());

    for (int trial = 0; trial < 12; ++trial) {
        for (uint64_t i = 0; i < wbuf.size; ++i) wbuf.ptr[i] = static_cast<uint8_t>(rng() & 0xFFu);
        const Hash256 key = blake3_hash(&trial, sizeof(trial));
        CHECK(store.write_page(key, wbuf.ptr, wbuf.size).ok());
        CHECK(store.read_page(key, rbuf.ptr, rbuf.size).ok());
        CHECK(std::memcmp(wbuf.ptr, rbuf.ptr, wbuf.size) == 0);

        // Flip 1 random bit in the payload on disk and prove read_page rejects it!
        const std::string p = dir + "/" + hash_to_hex(key) + ".ips";
        std::fstream fs(p, std::ios::in | std::ios::out | std::ios::binary);
        CHECK(fs.good());
        const uint64_t bit_off = kSsdFileAlign + (rng() % kSsdFileAlign);
        fs.seekg(static_cast<std::streamoff>(bit_off));
        char b = 0;
        fs.read(&b, 1);
        b ^= static_cast<char>(1u << (rng() % 8));
        fs.seekp(static_cast<std::streamoff>(bit_off));
        fs.write(&b, 1);
        fs.close();

        Status st = store.read_page(key, rbuf.ptr, rbuf.size);
        CHECK(!st.ok());
        CHECK(st.code == ErrorCode::FormatError);
    }

    store.close();
    std::filesystem::remove_all(dir, ec);
}

void prop_prometheus_invariants(std::mt19937_64& rng) {
    for (int trial = 0; trial < 50; ++trial) {
        PrometheusSnapshot s;
        s.metric_prefix            = (trial % 2 == 0) ? "ext_engine" : "bad-prefix!@#";
        s.spec_enabled             = (rng() & 1u) != 0;
        s.ssd_cache_read_secs_tot  = (trial % 5 == 0) ? std::numeric_limits<double>::quiet_NaN() : 1.25;
        s.gpu_step_seconds_sum     = (trial % 7 == 0) ? std::numeric_limits<double>::infinity() : 2.5;
        s.ple_gather_seconds       = (trial % 3 == 0) ? -1.0 : 0.42;

        std::string text = format_prometheus_metrics(s, "my_family", 2);
        const bool has_spec = text.find("vllm:spec_decode_") != std::string::npos;
        CHECK(has_spec == s.spec_enabled);
        CHECK(text.find(" nan") == std::string::npos);
        CHECK(text.find(" inf") == std::string::npos);
        CHECK(text.find(" -inf") == std::string::npos);
        const bool has_ple = text.find("_ple_gather_seconds") != std::string::npos;
        CHECK(has_ple == (s.ple_gather_seconds >= 0.0));
    }
}

void prop_dp_router_accounting(std::mt19937_64& rng) {
    example::ReferenceTokenizer tok;
    std::unique_ptr<DpRouterEngine> dp;
    CHECK(DpRouterEngine::create_with_factory(
        EngineConfig{}, {0, 1, 2, 3},
        [&](const EngineConfig&, std::unique_ptr<Engine>* out) {
            *out = std::make_unique<example::ReferenceEngine>(tok);
            return Status::Ok();
        },
        &dp).ok());
    CHECK(dp->start().ok());

    for (uint64_t i = 1; i <= 100; ++i) {
        GenerationRequest req;
        req.request_id = i;
        req.prompt_tokens.resize(1 + (rng() % 32));
        for (auto& t : req.prompt_tokens) t = static_cast<int32_t>(rng() % 128);
        req.sampling.max_tokens = 1 + static_cast<uint32_t>(rng() % 16);
        if ((rng() % 5) == 0) {
            req.cancel_flag = std::make_shared<std::atomic<bool>>(true);
        }
        CHECK(dp->submit(req, [](const TokenStreamEvent&) {}).ok());
    }
    CHECK(dp->total_active_requests() == 0);
    dp->stop();
}

void prop_tekken_pretokenize_lossless(std::mt19937_64& rng) {
    static const char* kPool[] = {
        "a", "Z", " ", "\t", "\n", "\r\n", "0", "9", "/", ".", "!", "é", "🚀", "中", "assistant", "12345678"
    };
    constexpr size_t kPoolN = sizeof(kPool) / sizeof(kPool[0]);
    for (int trial = 0; trial < 200; ++trial) {
        std::string s;
        const size_t pieces = 1 + (rng() % 24);
        for (size_t i = 0; i < pieces; ++i) {
            s += kPool[rng() % kPoolN];
        }
        const auto toks = tekken_pretokenize(s);
        std::string rejoined;
        for (auto sv : toks) {
            CHECK(!sv.empty());
            rejoined.append(sv);
        }
        CHECK(rejoined == s);
    }
}

void prop_muse_glimmer_parser_chunk_invariance(std::mt19937_64& rng) {
    example::ReferenceTokenizer tok;
    auto run_with_chunks = [&](std::string_view stream, bool split_random) {
        auto parser = create_muse_glimmer_reasoning_parser(tok, /*starts_in_reasoning=*/false);
        auto* bf = dynamic_cast<detail::ByteFeedable*>(parser.get());
        CHECK(bf != nullptr);
        std::vector<ParsedStreamDelta> deltas;
        if (!split_random) {
            bf->feed_bytes(stream, &deltas);
        } else {
            size_t pos = 0;
            while (pos < stream.size()) {
                const size_t step = 1 + (rng() % 5);
                const size_t len = std::min(step, stream.size() - pos);
                bf->feed_bytes(stream.substr(pos, len), &deltas);
                pos += len;
            }
        }
        parser->flush(&deltas);
        std::string r, c;
        for (const auto& d : deltas) {
            if (d.channel == DeltaChannel::Reasoning) r += d.text;
            else if (d.channel == DeltaChannel::Content) c += d.text;
        }
        return std::pair<std::string, std::string>{std::move(r), std::move(c)};
    };

    const std::string streams[] = {
        " to=self<|message|>step 1 🚀<|eom|><|start|>assistant to=user<|message|>final answer<|eot|>",
        "assistant is a regular word at start of prefilled to=user content<|eot|>",
        "<|start|><|eom|>assistant after eom is content<|eot|>",
    };
    for (const auto& s : streams) {
        const auto ref = run_with_chunks(s, false);
        for (int trial = 0; trial < 25; ++trial) {
            const auto got = run_with_chunks(s, true);
            CHECK(got.first == ref.first);
            CHECK(got.second == ref.second);
        }
    }
}

void prop_kv_geometry_contract(std::mt19937_64& rng) {
    const KVDtype dtypes[] = {
        KVDtype::BF16, KVDtype::Q8_B32, KVDtype::WHT_KQ8B16_VQ8B32,
        KVDtype::WHT_KQ8B16_VQ4B32, KVDtype::FP8_E4M3, KVDtype::FP4_E2M1_G16,
    };
    for (int trial = 0; trial < 100; ++trial) {
        KVGeometrySpec spec{};
        spec.num_full_layers = 1 + static_cast<uint32_t>(rng() % 16);
        spec.num_kv_heads    = 1 + static_cast<uint32_t>(rng() % 8);
        spec.head_dim        = (trial % 3 == 0) ? 128u : (32u * (1u + static_cast<uint32_t>(rng() % 4)));
        const uint32_t pt    = 32u * (1u + static_cast<uint32_t>(rng() % 8));
        const KVDtype dt     = dtypes[rng() % (sizeof(dtypes) / sizeof(dtypes[0]))];
        KVPoolGeometry g{};
        const Status st = KVPoolGeometry::compute(spec, dt, pt, &g);
        const bool is_wht = (dt == KVDtype::WHT_KQ8B16_VQ8B32 || dt == KVDtype::WHT_KQ8B16_VQ4B32);
        if (is_wht && spec.head_dim != 128) {
            CHECK(st.code == ErrorCode::Unsupported);
            continue;
        }
        CHECK(st.ok());
        const uint64_t elems = static_cast<uint64_t>(spec.num_kv_heads) * spec.head_dim;
        if (dt == KVDtype::FP8_E4M3) {
            CHECK(g.layer_token_bytes == elems + (elems / 32ULL) * 2ULL);
        } else if (dt == KVDtype::FP4_E2M1_G16) {
            CHECK(g.layer_token_bytes == (elems / 2ULL) + (elems / 16ULL));
        } else if (dt == KVDtype::BF16) {
            CHECK(g.layer_token_bytes == elems * 4ULL);
        }
        CHECK(g.page_bytes == g.layer_token_bytes * spec.num_full_layers * pt);
        CHECK((g.page_disk_bytes % kSsdFileAlign) == 0 && g.page_disk_bytes >= g.page_bytes);
    }
    // Malformed index config must fail cleanly.
    KVGeometrySpec bad{2, 2, 128, 0, 0, 64, 0};
    KVPoolGeometry out{};
    CHECK(!KVPoolGeometry::compute(bad, KVDtype::BF16, 256, &out).ok());
    KVGeometrySpec bad2{2, 2, 128, 0, 0, 0, 4};
    CHECK(!KVPoolGeometry::compute(bad2, KVDtype::BF16, 256, &out).ok());
}

} // namespace

int main() {
    std::mt19937_64 rng(0xA4EA7012C0DE2026ULL);
    prop_radix_pin_and_eviction(rng);
    prop_scheduler_progress(rng);
    prop_suffix_proposals_exist_in_history(rng);
    prop_ssd_bitflip_rejected(rng);
    prop_prometheus_invariants(rng);
    prop_dp_router_accounting(rng);
    prop_tekken_pretokenize_lossless(rng);
    prop_muse_glimmer_parser_chunk_invariance(rng);
    prop_kv_geometry_contract(rng);
    std::printf("prop_armature_core: ALL PASS\n");
    return 0;
}
