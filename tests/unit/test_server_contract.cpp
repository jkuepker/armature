// tests/unit/test_server_contract.cpp — End-to-end TCP HTTP/1.1 + SSE + Prometheus contract tests
// against a live `armature::OpenAiServer` mounted on `ReferenceEngine`.

#include "armature/server.hpp"
#include "reference_engine.hpp"
#include "reference_engine.cpp"

#include <arpa/inet.h>
#include "../test_check.hpp"
#include <cstdio>
#include <cstring>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <unistd.h>

using namespace armature;

namespace {

std::string http_request(uint16_t port,
                         const std::string& method,
                         const std::string& path,
                         const std::string& body = {}) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    CHECK(fd >= 0);

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(port);
    CHECK(::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1);
    CHECK(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);

    std::string req = method + " " + path + " HTTP/1.1\r\n"
                      "Host: 127.0.0.1\r\n"
                      "Connection: close\r\n";
    if (!body.empty()) {
        req += "Content-Type: application/json\r\n";
        req += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    }
    req += "\r\n" + body;

    size_t sent = 0;
    while (sent < req.size()) {
        ssize_t n = ::send(fd, req.data() + sent, req.size() - sent, 0);
        CHECK(n > 0);
        sent += static_cast<size_t>(n);
    }

    std::string resp;
    char buf[4096];
    while (true) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        resp.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);
    return resp;
}

void run_contract_suite(bool spec_enabled, const std::string& prefix) {
    example::ReferenceTokenizer tok;
    example::ReferenceChatTemplate tpl(tok);

    example::ReferenceEngineOptions opts;
    opts.model_id      = "test-model-" + prefix;
    opts.metric_prefix = prefix;
    opts.spec_enabled  = spec_enabled;
    example::ReferenceEngine engine(tok, opts);
    CHECK(engine.start().ok());

    HttpServerConfig hcfg;
    hcfg.host = "127.0.0.1";
    hcfg.port = 0; // ephemeral

    ServerLaunchMeta meta;
    meta.build_info   = "armature-test";
    meta.model_family = "reference";

    OpenAiServer srv(hcfg, &engine, &tok, &tpl, meta);
    CHECK(srv.start().ok());
    const uint16_t port = srv.bound_port();
    CHECK(port > 0);

    // 1. /health
    auto r = http_request(port, "GET", "/health");
    CHECK(r.find("200 OK") != std::string::npos);

    // 2. /v1/models
    r = http_request(port, "GET", "/v1/models");
    CHECK(r.find("200 OK") != std::string::npos);
    CHECK(r.find("\"max_model_len\":8192") != std::string::npos);
    CHECK(r.find(opts.model_id) != std::string::npos);

    // 3. /server_info (including generic extra_fields!)
    r = http_request(port, "GET", "/server_info");
    CHECK(r.find("200 OK") != std::string::npos);
    CHECK(r.find("\"backend_kind\":\"cpu_reference\"") != std::string::npos);
    CHECK(r.find("\"graph_capture\":false") != std::string::npos);

    // 4. /slots
    r = http_request(port, "GET", "/slots");
    CHECK(r.find("200 OK") != std::string::npos);
    CHECK(r.find("\"is_processing\":false") != std::string::npos);

    // 5. /v1/chat/completions (streaming SSE)
    const std::string chat_body = R"({"model":"test","messages":[{"role":"user","content":"hi"}],"max_tokens":16,"stream":true})";
    r = http_request(port, "POST", "/v1/chat/completions", chat_body);
    CHECK(r.find("200 OK") != std::string::npos);
    CHECK(r.find("text/event-stream") != std::string::npos);
    CHECK(r.find("data: [DONE]") != std::string::npos);

    // 6. /v1/completions with prompt_logprobs
    const std::string cmpl_body = R"({"model":"test","prompt":"abc","max_tokens":0,"prompt_logprobs":2,"stream":false})";
    r = http_request(port, "POST", "/v1/completions", cmpl_body);
    CHECK(r.find("200 OK") != std::string::npos);
    CHECK(r.find("\"prompt_logprobs\"") != std::string::npos);

    // 7. /metrics — CRITICAL localeval contract: omit vllm:spec_decode_* iff spec_enabled == false!
    r = http_request(port, "GET", "/metrics");
    CHECK(r.find("200 OK") != std::string::npos);
    CHECK(r.find("vllm:prompt_tokens_total") != std::string::npos);
    CHECK(r.find(prefix + "_starter_backend_ready 1") != std::string::npos);
    CHECK(r.find(prefix + "_model_info{family=\"reference\",format=\"v1\"} 1") != std::string::npos);
    const bool has_spec = (r.find("vllm:spec_decode_") != std::string::npos);
    CHECK(has_spec == spec_enabled);

    srv.stop();
    engine.stop();
}

} // namespace

int main() {
    run_contract_suite(/*spec_enabled=*/false, "mygpu_plain");
    run_contract_suite(/*spec_enabled=*/true, "mygpu_spec");
    std::printf("test_server_contract: ALL PASS\n");
    return 0;
}
