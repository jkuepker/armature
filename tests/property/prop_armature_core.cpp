// tests/property/prop_armature_core.cpp — Deterministic-seed randomized property tests
// covering RadixTree, Scheduler, SuffixAutomaton, SsdStore corruption/eviction,
// DpRouterEngine load/accounting, and PrometheusSnapshot invariants.

#include "armature/cache.hpp"
#include "armature/dp_router.hpp"
#include "armature/registry.hpp"
#include "armature/server.hpp"
#include "armature/tokenizer.hpp"
#include "reference_engine.hpp"
#include "reference_engine.cpp"
#include "tokenizer/nemochonk_specials.hpp"
#include "tokenizer/tokenizer_internal.hpp"

#include "../test_check.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <random>
#include <set>
#include <unordered_map>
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

void prop_cache_overflow_guards(std::mt19937_64& rng) {
    const KVDtype dtypes[] = {
        KVDtype::BF16, KVDtype::Q8_B32, KVDtype::FP8_E4M3, KVDtype::FP4_E2M1_G16,
    };
    const uint32_t max_u32 = std::numeric_limits<uint32_t>::max();
    for (int trial = 0; trial < 40; ++trial) {
        KVGeometrySpec spec{};
        spec.num_full_layers = max_u32;
        spec.num_kv_heads    = (trial % 2 == 0) ? max_u32 : (1u << 28);
        spec.head_dim        = (trial % 2 == 0) ? max_u32 : (1u << 28);
        // Ensure quantized divisibility check doesn't mask overflow checks.
        if (dtypes[trial % 4] != KVDtype::BF16) {
            spec.head_dim = 0xFFFFFFE0u; // multiple of 32
        }
        const uint32_t pt = max_u32;
        KVPoolGeometry out{};
        out.page_bytes = 0xDEADBEEFULL;
        const Status st = KVPoolGeometry::compute(spec, dtypes[trial % 4], pt, &out);
        CHECK(!st.ok());
        CHECK(st.code == ErrorCode::InvalidArgument);
        CHECK(out.page_bytes == 0xDEADBEEFULL);
    }

    // Specific align_up overflow cases: > UINT64_MAX - (64 MiB - 1) overflows 64 MiB bucket align.
    const uint64_t near_max[] = {
        std::numeric_limits<uint64_t>::max(),
        std::numeric_limits<uint64_t>::max() - 1,
        std::numeric_limits<uint64_t>::max() - kSsdFileAlign + 1,
        std::numeric_limits<uint64_t>::max() - (64ULL * 1024 * 1024) + 2,
        std::numeric_limits<uint64_t>::max() - (rng() % (kSsdFileAlign - 1)),
    };
    for (uint64_t bytes : near_max) {
        CHECK(AlignedBuffer::bucket_capacity(bytes) == 0);
        AlignedBuffer buf;
        const Status st = AlignedBuffer::allocate(bytes, &buf);
        CHECK(!st.ok());
        CHECK(st.code == ErrorCode::OutOfMemory || st.code == ErrorCode::InvalidArgument);
        CHECK(!buf.valid());
    }
    // Exact largest 64 MiB-aligned uint64_t fits bucket_capacity, but allocation must still fail cleanly.
    {
        const uint64_t largest_bucket = std::numeric_limits<uint64_t>::max() - (64ULL * 1024 * 1024) + 1;
        CHECK(AlignedBuffer::bucket_capacity(largest_bucket) == largest_bucket);
        AlignedBuffer buf;
        CHECK(!AlignedBuffer::allocate(largest_bucket, &buf).ok());
        CHECK(!buf.valid());
    }
    // Random huge sizes strictly above 64 MiB alignment boundary must never wrap to 0.
    for (int trial = 0; trial < 20; ++trial) {
        const uint64_t bytes = std::numeric_limits<uint64_t>::max() - (rng() % (64ULL * 1024 * 1024 - 1));
        CHECK(AlignedBuffer::bucket_capacity(bytes) == 0);
        AlignedBuffer buf;
        CHECK(!AlignedBuffer::allocate(bytes, &buf).ok());
    }
}

void prop_ssd_leaf_corrupt_payload_rejected(std::mt19937_64& rng) {
    const std::string dir = (std::filesystem::temp_directory_path() / "armature_prop_ssd_leaf").string();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    KVGeometrySpec spec{2, 2, 64, 0, 0, 0, 0};
    KVPoolGeometry geom;
    CHECK(KVPoolGeometry::compute(spec, KVDtype::BF16, 32, &geom).ok());
    const Hash256 fp = blake3_hash("prop_leaf_fp", 12);

    SsdStore store;
    const uint64_t max_bytes = 256ULL * 1024;
    CHECK(store.open(dir, max_bytes, fp, geom, {"prop_family", 1}).ok());

    RecurrentStateSnapshot snap;
    snap.entry_hash     = blake3_hash("leaf_key_1", 10);
    snap.build_fp       = fp;
    snap.prompt_len     = 16;
    snap.model_family   = "prop_family";
    snap.layout_version = 1;
    snap.num_sections   = 1;
    snap.sections[0]    = {snapshot_tag('S', 'T', 'A', 'T'), 0, 0, kSsdFileAlign};
    CHECK(AlignedBuffer::allocate(kSsdFileAlign, &snap.payload).ok());
    for (uint64_t i = 0; i < kSsdFileAlign; ++i) snap.payload.ptr[i] = static_cast<uint8_t>(rng() & 0xFFu);
    CHECK(store.write_leaf_snapshot(snap).ok());

    RecurrentStateSnapshot good_out;
    CHECK(store.read_leaf_snapshot(snap.entry_hash, &good_out).ok());
    CHECK(good_out.payload_bytes() == kSsdFileAlign);

    const std::string path = dir + "/" + hash_to_hex(snap.entry_hash) + ".idt";
    const uint64_t bad_sizes[] = {
        kSsdFileAlign * 2,                                    // > actual file size
        max_bytes + kSsdFileAlign,                            // > max_bytes
        3ULL * 1024 * 1024 * 1024,                            // 3 GiB (OOM risk)
        64ULL * 1024 * 1024 * 1024,                           // 64 GiB (OOM risk)
        std::numeric_limits<uint64_t>::max(),                 // wrap align_up
        std::numeric_limits<uint64_t>::max() - kSsdFileAlign + 1,
        std::numeric_limits<uint64_t>::max() - (kSsdFileAlign - 1),
    };
    const size_t off = offsetof(SsdLeafTailHeaderV2, payload_bytes);
    for (uint64_t bad : bad_sizes) {
        std::fstream fs(path, std::ios::in | std::ios::out | std::ios::binary);
        CHECK(fs.good());
        fs.seekp(static_cast<std::streamoff>(off));
        fs.write(reinterpret_cast<const char*>(&bad), sizeof(bad));
        fs.close();

        RecurrentStateSnapshot out;
        const Status st = store.read_leaf_snapshot(snap.entry_hash, &out);
        CHECK(!st.ok());
        CHECK(st.code == ErrorCode::FormatError);
        CHECK(!out.payload.valid());
    }

    // Randomized huge aligned values must also be rejected cleanly.
    for (int trial = 0; trial < 10; ++trial) {
        const uint64_t bad = ((rng() % (1ULL << 40)) + 2ULL) * kSsdFileAlign;
        std::fstream fs(path, std::ios::in | std::ios::out | std::ios::binary);
        CHECK(fs.good());
        fs.seekp(static_cast<std::streamoff>(off));
        fs.write(reinterpret_cast<const char*>(&bad), sizeof(bad));
        fs.close();

        RecurrentStateSnapshot out;
        const Status st = store.read_leaf_snapshot(snap.entry_hash, &out);
        CHECK(!st.ok());
        CHECK(st.code == ErrorCode::FormatError);
    }

    store.close();
    std::filesystem::remove_all(dir, ec);
}

std::string b64_encode_test(std::string_view in) {
    static constexpr char kA[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    size_t i = 0;
    while (i < in.size()) {
        const uint32_t b0 = static_cast<uint8_t>(in[i++]);
        const bool has1 = i < in.size();
        const uint32_t b1 = has1 ? static_cast<uint8_t>(in[i++]) : 0;
        const bool has2 = i < in.size();
        const uint32_t b2 = has2 ? static_cast<uint8_t>(in[i++]) : 0;
        const uint32_t tri = (b0 << 16) | (b1 << 8) | b2;
        out.push_back(kA[(tri >> 18) & 0x3Fu]);
        out.push_back(kA[(tri >> 12) & 0x3Fu]);
        out.push_back(has1 ? kA[(tri >> 6) & 0x3Fu] : '=');
        out.push_back(has2 ? kA[tri & 0x3Fu] : '=');
    }
    return out;
}

std::string escape_json_str(std::string_view s) {
    std::string out = "\"";
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else out.push_back(c);
    }
    out.push_back('"');
    return out;
}

std::string build_synthetic_tekken_json(const std::vector<std::string>& bpe_tokens,
                                        uint32_t num_special = 20,
                                        const std::vector<std::pair<uint32_t, std::string>>& extra_specials = {}) {
    std::string j = "{\"config\":{\"pattern\":" + escape_json_str(nemochonk_tok::kTekkenPattern) +
                    ",\"version\":\"v15\",\"default_num_special_tokens\":" + std::to_string(num_special) +
                    ",\"default_vocab_size\":" + std::to_string(num_special + bpe_tokens.size()) +
                    "},\"vocab\":[";
    for (size_t i = 0; i < bpe_tokens.size(); ++i) {
        if (i) j.push_back(',');
        j += "{\"rank\":" + std::to_string(i) + ",\"token_bytes\":\"" + b64_encode_test(bpe_tokens[i]) + "\"}";
    }
    j += "],\"special_tokens\":[";
    const std::pair<uint32_t, std::string> fixed[] = {
        {0, "<unk>"}, {1, "<s>"}, {2, "</s>"}, {3, "[INST]"}, {4, "[/INST]"},
        {5, "[AVAILABLE_TOOLS]"}, {6, "[/AVAILABLE_TOOLS]"}, {7, "[TOOL_RESULTS]"},
        {8, "[/TOOL_RESULTS]"}, {9, "[TOOL_CALLS]"}, {10, "[IMG]"}, {11, "<pad>"},
        {17, "[SYSTEM_PROMPT]"}, {18, "[/SYSTEM_PROMPT]"},
    };
    bool first = true;
    for (const auto& [id, s] : fixed) {
        if (id >= num_special) continue;
        if (!first) j.push_back(',');
        first = false;
        j += "{\"rank\":" + std::to_string(id) + ",\"token_str\":" + escape_json_str(s) + "}";
    }
    for (const auto& [id, s] : extra_specials) {
        if (!first) j.push_back(',');
        first = false;
        j += "{\"rank\":" + std::to_string(id) + ",\"token_str\":" + escape_json_str(s) + "}";
    }
    j += "]}";
    return j;
}

std::vector<int32_t> naive_bpe_oracle(std::string_view piece,
                                      const std::unordered_map<std::string, int32_t>& ranks,
                                      int32_t offset) {
    auto rank_of = [&](std::string_view sv) -> int32_t {
        auto it = ranks.find(std::string(sv));
        return it == ranks.end() ? std::numeric_limits<int32_t>::max() : it->second;
    };
    std::vector<int32_t> out;
    if (piece.empty()) return out;
    if (const int32_t r = rank_of(piece); r != std::numeric_limits<int32_t>::max()) {
        out.push_back(r + offset);
        return out;
    }
    std::vector<size_t> bounds(piece.size() + 1);
    for (size_t i = 0; i <= piece.size(); ++i) bounds[i] = i;
    while (bounds.size() > 2) {
        int32_t best = std::numeric_limits<int32_t>::max();
        size_t  bi   = 0;
        for (size_t i = 0; i + 2 < bounds.size(); ++i) {
            const int32_t r = rank_of(piece.substr(bounds[i], bounds[i + 2] - bounds[i]));
            if (r < best) {
                best = r;
                bi   = i;
            }
        }
        if (best == std::numeric_limits<int32_t>::max()) break;
        bounds.erase(bounds.begin() + static_cast<std::ptrdiff_t>(bi) + 1);
    }
    for (size_t i = 0; i + 1 < bounds.size(); ++i) {
        const int32_t r = rank_of(piece.substr(bounds[i], bounds[i + 1] - bounds[i]));
        out.push_back(r == std::numeric_limits<int32_t>::max() ? 0 : r + offset);
    }
    return out;
}

void prop_tekken_large_bpe_and_json_guards(std::mt19937_64& rng) {
    // 1. Long pretoken (>128 B, up to 4 KB) matches naive O(L^2) BPE oracle identically.
    constexpr uint32_t kNumSpecial = 20;
    std::vector<std::string> vocab;
    std::unordered_map<std::string, int32_t> rank_map;
    auto add_tok = [&](const std::string& t) {
        if (rank_map.emplace(t, static_cast<int32_t>(vocab.size())).second) {
            vocab.push_back(t);
        }
    };
    const std::string alpha = "abcdefgh";
    for (char c : alpha) add_tok(std::string(1, c));
    // Randomized 2-, 3-, and 4-byte merges across shuffled ranks.
    std::vector<std::string> merges;
    for (char a : alpha) {
        for (char b : alpha) {
            if ((rng() % 3) != 0) merges.push_back(std::string{a, b});
        }
    }
    for (int i = 0; i < 64; ++i) {
        const size_t len = 3 + (rng() % 3);
        std::string m;
        for (size_t k = 0; k < len; ++k) m.push_back(alpha[rng() % alpha.size()]);
        merges.push_back(std::move(m));
    }
    std::shuffle(merges.begin(), merges.end(), rng);
    for (const auto& m : merges) add_tok(m);

    std::unique_ptr<Tokenizer> tok;
    const std::string json = build_synthetic_tekken_json(vocab, kNumSpecial);
    CHECK(load_nemochonk_tokenizer_from_json(json, &tok).ok());

    // Exact parity vs naive oracle on 200..400 B random pieces (tests heap tie-breaking thoroughly).
    for (int trial = 0; trial < 8; ++trial) {
        const size_t len = 200 + (rng() % 200);
        std::string piece;
        piece.reserve(len);
        for (size_t i = 0; i < len; ++i) piece.push_back(alpha[rng() % alpha.size()]);
        std::vector<int32_t> got;
        CHECK(tok->encode(piece, false, &got).ok());
        const auto expected = naive_bpe_oracle(piece, rank_map, static_cast<int32_t>(kNumSpecial));
        CHECK(got == expected);
    }

    // 4 KB contiguous lowercase pretoken must run fast and decode losslessly.
    std::string big_piece;
    big_piece.reserve(4096);
    for (size_t i = 0; i < 4096; ++i) big_piece.push_back(alpha[rng() % alpha.size()]);
    std::vector<int32_t> big_ids;
    CHECK(tok->encode(big_piece, false, &big_ids).ok());
    CHECK(!big_ids.empty());
    CHECK(tok->decode(big_ids.data(), big_ids.size(), false) == big_piece);

    // 2. Corrupt JSON configs rejected BEFORE allocating huge arrays.
    const std::string bad_jsons[] = {
        // default_num_special_tokens > kMaxSafeVocabSize (4M)
        "{\"config\":{\"pattern\":" + escape_json_str(nemochonk_tok::kTekkenPattern) +
            ",\"default_num_special_tokens\":9999999},\"vocab\":[{\"rank\":0,\"token_bytes\":\"YQ==\"}],\"special_tokens\":[{\"rank\":9999998,\"token_str\":\"x\"}]}",
        // fractional default_num_special_tokens
        "{\"config\":{\"pattern\":" + escape_json_str(nemochonk_tok::kTekkenPattern) +
            ",\"default_num_special_tokens\":16.5},\"vocab\":[{\"rank\":0,\"token_bytes\":\"YQ==\"}],\"special_tokens\":[]}",
        // default_vocab_size > kMaxSafeVocabSize
        "{\"config\":{\"pattern\":" + escape_json_str(nemochonk_tok::kTekkenPattern) +
            ",\"default_num_special_tokens\":16,\"default_vocab_size\":5000000},\"vocab\":[{\"rank\":0,\"token_bytes\":\"YQ==\"}],\"special_tokens\":[]}",
        // fractional default_vocab_size
        "{\"config\":{\"pattern\":" + escape_json_str(nemochonk_tok::kTekkenPattern) +
            ",\"default_num_special_tokens\":16,\"default_vocab_size\":18.25},\"vocab\":[{\"rank\":0,\"token_bytes\":\"YQ==\"}],\"special_tokens\":[]}",
        // huge special_tokens rank (1e30)
        "{\"config\":{\"pattern\":" + escape_json_str(nemochonk_tok::kTekkenPattern) +
            ",\"default_num_special_tokens\":16},\"vocab\":[{\"rank\":0,\"token_bytes\":\"YQ==\"}],\"special_tokens\":[{\"rank\":1e30,\"token_str\":\"x\"}]}",
        // trailing garbage after base64 '=' padding
        "{\"config\":{\"pattern\":" + escape_json_str(nemochonk_tok::kTekkenPattern) +
            ",\"default_num_special_tokens\":16},\"vocab\":[{\"rank\":0,\"token_bytes\":\"YQ==!\"}],\"special_tokens\":[]}",
        "{\"config\":{\"pattern\":" + escape_json_str(nemochonk_tok::kTekkenPattern) +
            ",\"default_num_special_tokens\":16},\"vocab\":[{\"rank\":0,\"token_bytes\":\"YQ=X\"}],\"special_tokens\":[]}",
    };
    for (const auto& bj : bad_jsons) {
        std::unique_ptr<Tokenizer> bad_tok;
        const Status st = load_nemochonk_tokenizer_from_json(bj, &bad_tok);
        CHECK(!st.ok());
        CHECK(st.code == ErrorCode::FormatError);
    }

    // 3. Invalid UTF-8 sequences (overlong, surrogate, >U+10FFFF) stay lossless & never stall.
    const std::string bad_utf8_inputs[] = {
        std::string("\xC0\xAF", 2),             // overlong 2-byte '/'
        std::string("\xE0\x80\xAF", 3),         // overlong 3-byte
        std::string("\xF0\x80\x80\xAF", 4),     // overlong 4-byte
        std::string("\xED\xA0\x80", 3),         // surrogate U+D800
        std::string("\xED\xBF\xBF", 3),         // surrogate U+DFFF
        std::string("\xF4\x90\x80\x80", 4),     // > U+10FFFF
    };
    for (const auto& s : bad_utf8_inputs) {
        const auto toks = tekken_pretokenize(s);
        std::string rejoined;
        for (auto sv : toks) {
            CHECK(!sv.empty());
            rejoined.append(sv);
        }
        CHECK(rejoined == s);
    }
}

void prop_registry_reentrant_no_deadlock() {
    class ReentrantTok final : public Tokenizer {
    public:
        std::string kind() const override { return "test_reentrant_parser_kind"; }
        uint32_t vocab_size_real() const noexcept override { return 4; }
        const SpecialTokenIds& special_ids() const noexcept override { return sp_; }
        int32_t eos_token_id() const noexcept override { return 2; }
        int32_t pad_token_id() const noexcept override { return 0; }
        Status encode(std::string_view, bool, std::vector<int32_t>* out) const override {
            out->clear();
            return Status::Ok();
        }
        std::string decode(const int32_t*, size_t, bool) const override { return {}; }
        std::string token_piece(int32_t) const override { return {}; }
        std::optional<int32_t> special_token_id(std::string_view) const override { return std::nullopt; }
    private:
        SpecialTokenIds sp_{};
    };
    class ReentrantTpl final : public ChatTemplateRenderer {
    public:
        Status render(const std::vector<ChatMessage>&,
                      const ChatRenderOptions&,
                      std::string* out_rendered) const override {
            if (out_rendered) out_rendered->clear();
            return Status::Ok();
        }
        Status encode_chat(const std::vector<ChatMessage>&,
                           const ChatRenderOptions&,
                           std::vector<int32_t>* out_ids,
                           bool* out_starts_in_reasoning) const override {
            if (out_ids) out_ids->clear();
            if (out_starts_in_reasoning) *out_starts_in_reasoning = false;
            return Status::Ok();
        }
    };
    class ReentrantParser final : public StreamDeltaParser {
    public:
        void reset() override {}
        void feed(int32_t, std::vector<ParsedStreamDelta>*) override {}
        void flush(std::vector<ParsedStreamDelta>*) override {}
    };

    register_tokenizer_kind("test_reentrant_tok_outer", [](const TokenizerLoadSpec&, std::unique_ptr<Tokenizer>* out) {
        return Tokenizer::load({"test_reentrant_tok_inner", ""}, out);
    });
    register_tokenizer_kind("test_reentrant_tok_inner", [](const TokenizerLoadSpec&, std::unique_ptr<Tokenizer>* out) {
        *out = std::make_unique<ReentrantTok>();
        return Status::Ok();
    });
    std::unique_ptr<Tokenizer> tok;
    CHECK(Tokenizer::load({"test_reentrant_tok_outer", ""}, &tok).ok());
    CHECK(tok != nullptr);

    register_chat_template("test_reentrant_tpl_outer", [](const Tokenizer& t, std::unique_ptr<ChatTemplateRenderer>* out) {
        return ChatTemplateRenderer::create("test_reentrant_tpl_inner", t, out);
    });
    register_chat_template("test_reentrant_tpl_inner", [](const Tokenizer&, std::unique_ptr<ChatTemplateRenderer>* out) {
        *out = std::make_unique<ReentrantTpl>();
        return Status::Ok();
    });
    std::unique_ptr<ChatTemplateRenderer> tpl;
    CHECK(ChatTemplateRenderer::create("test_reentrant_tpl_outer", *tok, &tpl).ok());
    CHECK(tpl != nullptr);

    int depth = 0;
    register_stream_parser("test_reentrant_parser_kind", [&](const Tokenizer& t, bool sir) -> std::unique_ptr<StreamDeltaParser> {
        if (++depth == 1) {
            return StreamDeltaParser::create(t, sir);
        }
        return std::make_unique<ReentrantParser>();
    });
    auto parser = StreamDeltaParser::create(*tok, false);
    CHECK(parser != nullptr);
    CHECK(depth == 2);
}

void prop_muse_glimmer_long_header_and_tool_index(std::mt19937_64& rng) {
    example::ReferenceTokenizer tok;
    auto run_stream = [&](std::string_view stream, bool split_random) {
        auto parser = create_muse_glimmer_reasoning_parser(tok, false);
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
        return deltas;
    };

    // 1. Runaway headers around and beyond kMaxHeaderBytes (256 B) must be chunk-invariant.
    const size_t header_lens[] = {250, 254, 256, 257, 260, 300, 512};
    for (size_t hl : header_lens) {
        const std::string body = " to=" + std::string(hl - 4, 'x');
        for (bool with_msg : {true, false}) {
            const std::string stream = with_msg ? (body + "<|message|>hello world<|eot|>") : body;
            const auto ref = run_stream(stream, false);
            std::string ref_r, ref_c;
            for (const auto& d : ref) {
                if (d.channel == DeltaChannel::Reasoning) ref_r += d.text;
                else if (d.channel == DeltaChannel::Content) ref_c += d.text;
            }
            for (int trial = 0; trial < 10; ++trial) {
                const auto got = run_stream(stream, true);
                std::string got_r, got_c;
                for (const auto& d : got) {
                    if (d.channel == DeltaChannel::Reasoning) got_r += d.text;
                    else if (d.channel == DeltaChannel::Content) got_c += d.text;
                }
                CHECK(got_r == ref_r);
                CHECK(got_c == ref_c);
            }
        }
    }

    // 2. Multi-tool-call stream increments tool_call_index sequentially (0, 1, 2, ...).
    for (int trial = 0; trial < 10; ++trial) {
        const uint32_t ncalls = 2 + static_cast<uint32_t>(rng() % 7);
        std::string stream = " to=tools<|message|><atem:function_calls>";
        for (uint32_t i = 0; i < ncalls; ++i) {
            stream += "<atem:invoke name=\"fn_" + std::to_string(i) +
                      "\"><atem:parameter name=\"x\">" + std::to_string(i) + "</atem:parameter></atem:invoke>";
        }
        stream += "</atem:function_calls><|eom|>";
        const auto deltas = run_stream(stream, (trial % 2) == 1);
        uint32_t seen = 0;
        for (const auto& d : deltas) {
            if (d.channel != DeltaChannel::ToolCall) continue;
            CHECK(d.tool_call_index == seen);
            CHECK(d.tool_call.id == "call_" + std::to_string(seen));
            CHECK(d.tool_call.name == "fn_" + std::to_string(seen));
            ++seen;
        }
        CHECK(seen == ncalls);
    }
}

void prop_nemochonk_malformed_call_id_fallback(std::mt19937_64& rng) {
    constexpr uint32_t kNumSpecial = 20;
    constexpr int32_t  kTokToolCalls = 9;
    constexpr int32_t  kTokCallId    = 12;
    constexpr int32_t  kTokArgs      = 13;
    const std::vector<std::string> vocab = {"f", "n", "x", "{", "}"};
    const std::vector<std::pair<uint32_t, std::string>> extras = {
        {kTokCallId, "[CALL_ID]"},
        {kTokArgs, "[ARGS]"},
    };
    std::unique_ptr<Tokenizer> tok;
    CHECK(load_nemochonk_tokenizer_from_json(build_synthetic_tekken_json(vocab, kNumSpecial, extras), &tok).ok());

    auto tok_id = [&](std::string_view ch) -> int32_t {
        std::vector<int32_t> ids;
        CHECK(tok->encode(ch, false, &ids).ok());
        CHECK(ids.size() == 1);
        return ids[0];
    };
    const int32_t id_f = tok_id("f");
    const int32_t id_x = tok_id("x");
    const int32_t id_l = tok_id("{");

    for (int trial = 0; trial < 30; ++trial) {
        auto parser = create_nemochonk_reasoning_parser(*tok, false);
        std::vector<ParsedStreamDelta> deltas;
        const bool send_call_id_tok = (trial % 3) != 0;
        const bool send_call_id_val = send_call_id_tok && ((rng() & 1u) != 0);
        const bool send_bad_args    = (rng() & 1u) != 0;

        parser->feed(kTokToolCalls, &deltas);
        parser->feed(id_f, &deltas);
        if (send_call_id_tok) {
            parser->feed(kTokCallId, &deltas);
            if (send_call_id_val) parser->feed(id_x, &deltas);
        }
        if (send_bad_args) {
            parser->feed(kTokArgs, &deltas);
            parser->feed(id_l, &deltas); // unclosed JSON -> malformed fallback
        }
        parser->flush(&deltas);

        std::string content;
        for (const auto& d : deltas) {
            CHECK(d.channel == DeltaChannel::Content);
            content += d.text;
        }
        const bool has_call_id_lit = content.find("[CALL_ID]") != std::string::npos;
        CHECK(has_call_id_lit == send_call_id_tok);
    }
}

void prop_dp_router_duplicate_request_id(std::mt19937_64& rng) {
    struct HeldReq {
        uint64_t request_id = 0;
        std::shared_ptr<std::atomic<bool>> cancel_flag;
        TokenCallback cb;
    };
    struct HoldingEngine final : public Engine {
        std::mutex mu;
        std::vector<HeldReq> held;
        bool ready = true;

        std::string family() const override { return "hold_test"; }
        Status start() override { ready = true; return Status::Ok(); }
        void stop() override { ready = false; }
        bool is_ready() const noexcept override { return ready; }
        Status submit(GenerationRequest req, TokenCallback on_event) override {
            std::lock_guard<std::mutex> lk(mu);
            held.push_back({req.request_id, req.cancel_flag, std::move(on_event)});
            return Status::Ok();
        }
        Status eval_prompt_logprobs(const std::vector<int32_t>&, uint32_t, PromptLogprobsResult*) override {
            return Status::Err(ErrorCode::Unsupported, "unused");
        }
        Status set_runtime_ab_flags(bool, bool, float) override { return Status::Ok(); }
        PrometheusSnapshot metrics_snapshot() const override { return {}; }
        std::vector<SlotStatus> slots_status() const override { return {}; }
        ServerInfo server_info() const override { return {}; }
    };

    std::vector<HoldingEngine*> raw_reps;
    std::vector<std::unique_ptr<Engine>> reps;
    for (int i = 0; i < 4; ++i) {
        auto e = std::make_unique<HoldingEngine>();
        raw_reps.push_back(e.get());
        reps.push_back(std::move(e));
    }
    std::unique_ptr<DpRouterEngine> dp;
    CHECK(DpRouterEngine::create_from_replicas(std::move(reps), &dp).ok());
    CHECK(dp->start().ok());

    auto finish_all_on = [&](uint64_t rid) {
        TokenStreamEvent ev;
        ev.finish_reason = FinishReason::Stop;
        for (HoldingEngine* r : raw_reps) {
            std::vector<TokenCallback> to_fire;
            {
                std::lock_guard<std::mutex> lk(r->mu);
                for (auto it = r->held.begin(); it != r->held.end();) {
                    if (it->request_id == rid) {
                        to_fire.push_back(std::move(it->cb));
                        it = r->held.erase(it);
                    } else {
                        ++it;
                    }
                }
            }
            for (auto& cb : to_fire) cb(ev);
        }
    };

    for (int trial = 0; trial < 20; ++trial) {
        const uint64_t rid = 1 + (rng() % 5);
        GenerationRequest req1;
        req1.request_id = rid;
        req1.prompt_tokens = {static_cast<int32_t>(trial + 1), 2, 3};
        req1.cancel_flag = std::make_shared<std::atomic<bool>>(false);
        CHECK(dp->submit(req1, [](const TokenStreamEvent&) {}).ok());
        const auto rep0 = dp->replica_for_request(rid);
        CHECK(rep0.has_value());
        CHECK(dp->total_active_requests() == 1);

        // Duplicate active caller-supplied request_id must be rejected cleanly without clobbering.
        GenerationRequest dup;
        dup.request_id = rid;
        dup.prompt_tokens = {99, 100, 101};
        dup.cancel_flag = std::make_shared<std::atomic<bool>>(false);
        const Status dup_st = dp->submit(dup, [](const TokenStreamEvent&) {});
        CHECK(!dup_st.ok());
        CHECK(dup_st.code == ErrorCode::InvalidArgument);
        CHECK(dp->total_active_requests() == 1);
        CHECK(dp->replica_for_request(rid) == rep0);

        // Synthetic request_id == 0 must not collide with active rid (even when rid == 1).
        GenerationRequest syn;
        syn.request_id = 0;
        syn.prompt_tokens = {7, 8, 9};
        CHECK(dp->submit(syn, [](const TokenStreamEvent&) {}).ok());
        CHECK(dp->total_active_requests() == 2);

        // cancel(rid) must hit original req1, not dup.
        CHECK(dp->cancel(rid));
        CHECK(req1.cancel_flag->load(std::memory_order_acquire));
        CHECK(!dup.cancel_flag->load(std::memory_order_acquire));

        finish_all_on(rid);
        CHECK(!dp->replica_for_request(rid).has_value());
        CHECK(dp->total_active_requests() == 1);

        // Drain the synthetic request as well.
        std::vector<uint64_t> remaining;
        for (HoldingEngine* r : raw_reps) {
            std::lock_guard<std::mutex> lk(r->mu);
            for (const auto& h : r->held) remaining.push_back(h.request_id);
        }
        for (uint64_t r : remaining) finish_all_on(r);
        CHECK(dp->total_active_requests() == 0);

        // Reusing rid after release must succeed.
        GenerationRequest reuse;
        reuse.request_id = rid;
        reuse.prompt_tokens = {1, 2, 3};
        CHECK(dp->submit(reuse, [](const TokenStreamEvent&) {}).ok());
        finish_all_on(rid);
        CHECK(dp->total_active_requests() == 0);
    }
    dp->stop();
}

void prop_suffix_last_match_len(std::mt19937_64& rng) {
    constexpr int32_t kStop = 99;
    for (int trial = 0; trial < 80; ++trial) {
        const uint32_t min_n = 2 + static_cast<uint32_t>(rng() % 4);
        const uint32_t conf  = min_n + 4;
        auto sam = cache::create_suffix_automaton(min_n, conf, 8, 3, {kStop});
        CHECK(sam->last_match_len() == 0);

        std::vector<int32_t> hist;
        for (int step = 0; step < 64; ++step) {
            const int32_t tok = ((rng() % 11) == 0) ? kStop : static_cast<int32_t>(rng() % 3);
            hist.push_back(tok);
            sam->ingest(&tok, 1);

            int32_t draft[8] = {};
            const uint32_t k = sam->propose(draft, 8);
            const size_t ml  = sam->last_match_len();
            CHECK((ml > 0) == (k > 0));

            if (ml > 0) {
                // Verify exact longest earlier occurrence length of the active suffix (excluding self).
                size_t naive_best = 0;
                for (size_t end = 0; end + 1 < hist.size(); ++end) {
                    size_t l = 0;
                    while (l <= end && hist[end - l] == hist[hist.size() - 1 - l]) {
                        ++l;
                    }
                    if (l > naive_best) naive_best = l;
                }
                CHECK(ml == naive_best);
                CHECK(ml >= min_n);
            }
        }

        // Hysteresis cooldown suppresses below-confident matches for last_match_len() too.
        sam->reset();
        CHECK(sam->last_match_len() == 0);
        const std::vector<int32_t> pat = {1, 2, 3, 4, 1, 2, 3}; // match_len = 3
        auto sam2 = cache::create_suffix_automaton(2, 6, 8, 3, {kStop});
        sam2->ingest(pat.data(), pat.size());
        CHECK(sam2->last_match_len() == 3);
        sam2->record_outcome(2, 0);
        sam2->record_outcome(2, 0); // enters cooldown + hysteresis_bonus = 2 (req_min = 4)
        CHECK(sam2->last_match_len() == 0);
        int32_t draft[8] = {};
        CHECK(sam2->propose(draft, 8) == 0);
        // Accepting resets hysteresis.
        sam2->record_outcome(2, 1);
        CHECK(sam2->last_match_len() == 3);

        // Match whose continuation begins at a stop token reports last_match_len() == 0.
        sam2->reset();
        const std::vector<int32_t> stop_next = {1, 2, 3, kStop, 1, 2, 3};
        sam2->ingest(stop_next.data(), stop_next.size());
        CHECK(sam2->last_match_len() == 0);
        CHECK(sam2->propose(draft, 8) == 0);
    }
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
    prop_cache_overflow_guards(rng);
    prop_ssd_leaf_corrupt_payload_rejected(rng);
    prop_tekken_large_bpe_and_json_guards(rng);
    prop_registry_reentrant_no_deadlock();
    prop_muse_glimmer_long_header_and_tool_index(rng);
    prop_nemochonk_malformed_call_id_fallback(rng);
    prop_dp_router_duplicate_request_id(rng);
    prop_suffix_last_match_len(rng);
    std::printf("prop_armature_core: ALL PASS\n");
    return 0;
}
