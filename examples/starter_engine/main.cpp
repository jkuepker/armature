// examples/starter_engine/main.cpp — Standalone starter OpenAI server using `armature::core`.

#include "armature/server.hpp"
#include "reference_engine.hpp"

#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <thread>

namespace {
std::atomic<bool> g_stop{false};
void on_sig(int) { g_stop.store(true, std::memory_order_release); }
} // namespace

int main(int argc, char** argv) {
    armature::HttpServerConfig http_cfg;
    armature::example::ReferenceEngineOptions eng_opts;

    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i]);
        if (arg == "--host" && i + 1 < argc) {
            http_cfg.host = argv[++i];
        } else if (arg == "--port" && i + 1 < argc) {
            http_cfg.port = static_cast<uint16_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--spec") {
            eng_opts.spec_enabled = true;
        }
    }

    armature::example::ReferenceTokenizer tok;
    armature::example::ReferenceChatTemplate tpl(tok);
    armature::example::ReferenceEngine engine(tok, eng_opts);
    if (auto st = engine.start(); !st.ok()) {
        std::fprintf(stderr, "engine start failed: %s\n", st.message.c_str());
        return 1;
    }

    armature::ServerLaunchMeta meta;
    meta.build_info   = "armature-reference v0.1 C++20";
    meta.model_family = "reference";

    armature::OpenAiServer srv(http_cfg, &engine, &tok, &tpl, meta);
    if (auto st = srv.start(); !st.ok()) {
        std::fprintf(stderr, "server start failed: %s\n", st.message.c_str());
        return 1;
    }

    std::printf("armature-reference listening on http://%s:%u\n", http_cfg.host.c_str(), srv.bound_port());
    std::fflush(stdout);

    std::signal(SIGINT, on_sig);
    std::signal(SIGTERM, on_sig);
    while (!g_stop.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    srv.stop();
    engine.stop();
    return 0;
}
