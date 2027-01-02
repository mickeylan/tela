#include "common/serve_fixture.h"
#include "common/test_support.h"
#include "core/base64.h"
#include "core/os.h"
#include "core/parse.h"
#include "engine/pipeline_types.h"
#include "serve/http.h"

#include <nlohmann/json.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace tela::engine {

std::span<const Family> families() {
    static const std::array<Family, 3> k_test_families = {{
        Family{
            .name = "h3",
            .decode_spec =
                DecodeSpec{
                    .supported = true,
                    .max_segments = 64,
                    .default_fps = 24.0,
                    .legacy_format = "tela_av_latent_v1",
                    .quant_part = "vae-video-dec",
                },
        },
        Family{
            .name = "magi2",
            .decode_spec =
                DecodeSpec{
                    .supported = true,
                    .max_segments = 256,
                    .default_fps = 25.0,
                    .allowed_fps = {12.5, 25.0, 0.0, 0.0},
                    .allowed_fps_count = 2,
                },
        },
        Family{
            .name = "seedvr2",
            .decode_spec = DecodeSpec{.supported = false},
        },
    }};
    return k_test_families;
}

}  // namespace tela::engine

namespace {

namespace fs = std::filesystem;
namespace serve = tela::serve;
namespace engine = tela::engine;
using check::require;
using tela::serve_test::ClientResponse;
using tela::serve_test::Header;
using tela::serve_test::MultipartPart;
using tela::serve_test::OwnedSocket;

void write_bytes_file(const fs::path& path, std::string_view data) {
    std::FILE* fp = tela::os::open_file_write(path);
    require(fp != nullptr, "open_file_write failed");
    if (!data.empty()) {
        require(std::fwrite(data.data(), 1, data.size(), fp) == data.size(), "fwrite failed");
    }
    require(std::fclose(fp) == 0, "fclose failed");
}

std::string make_safetensors_bytes(const nlohmann::json& metadata = nlohmann::json::object(),
                                   std::string_view tensor_name = "video",
                                   std::string_view payload = std::string_view("\x00\x00\x00\x00", 4)) {
    nlohmann::json hdr;
    hdr["__metadata__"] = metadata;
    hdr[std::string(tensor_name)] = {
        {"dtype", "F32"},
        {"shape", nlohmann::json::array({1})},
        {"data_offsets", nlohmann::json::array({0, payload.size()})},
    };
    const std::string hdr_str = hdr.dump();
    const std::uint64_t hdr_len = static_cast<std::uint64_t>(hdr_str.size());
    std::string out;
    out.resize(8);
    std::memcpy(out.data(), &hdr_len, 8);
    out += hdr_str;
    out.append(payload.data(), payload.size());
    return out;
}

std::string make_padded_safetensors_bytes(const nlohmann::json& metadata, std::size_t target_bytes) {
    std::string base = make_safetensors_bytes(metadata);
    if (base.size() < target_bytes) {
        base.resize(target_bytes, '\0');
    }
    return base;
}

std::string to_data_uri(std::string_view mime, std::string_view bytes) {
    return "data:" + std::string(mime) + ";base64," + tela::base64::encode(bytes);
}

nlohmann::json wait_terminal_job(int port, const std::string& id,
                                 std::span<const Header> hdrs = {}) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (std::chrono::steady_clock::now() < deadline) {
        const ClientResponse r = tela::serve_test::request(port, "GET", "/v1/videos/" + id, hdrs);
        require(r.status == 200, "poll GET /v1/videos/{id} must return 200");
        const nlohmann::json j = nlohmann::json::parse(r.body);
        const std::string st = j.value("status", "");
        if (st == "completed" || st == "failed") return j;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    throw std::runtime_error("timed out waiting for video job " + id);
}

std::size_t count_files_with_ext(const fs::path& dir, std::string_view ext) {
    std::size_t n = 0;
    std::error_code ec;
    for (const fs::directory_entry& e : fs::directory_iterator(dir, ec)) {
        if (e.is_regular_file(ec) && e.path().extension() == ext) ++n;
    }
    return n;
}

void test_decode_unset_returns_501() {
    serve::RenderBackend backend;
    serve::ServerOptions cfg;
    serve::Server server(std::move(backend), cfg);
    server.start();
    const int port = server.port();

    const std::string h3 = make_safetensors_bytes({{"family", "h3"}, {"format", "tela_av_latent_v1"}});
    const Header ct_json{"Content-Type", "application/json"};
    const ClientResponse r = tela::serve_test::request(
        port, "POST", "/v1/videos/decode", std::span<const Header>(&ct_json, 1),
        nlohmann::json{{"segments", nlohmann::json::array({to_data_uri("application/x-safetensors", h3)})}}
            .dump());
    require(r.status == 501, "unset decode_latents backend must return 501");
    require(nlohmann::json::parse(r.body)["error"]["code"] == "not_implemented",
            "501 error.code == not_implemented");
    server.stop();
}

void test_decode_validation_matrix_and_no_path_leak() {
    check::ScratchDir work("serve_decode_val_work");
    check::ScratchDir local_src("serve_decode_val_local");
    const std::string h3 = make_safetensors_bytes({{"family", "h3"}, {"format", "tela_av_latent_v1"}});
    const std::string h3_legacy = make_safetensors_bytes({{"format", "tela_av_latent_v1"}});
    const std::string magi2 = make_safetensors_bytes({{"family", "magi2"}});
    const std::string seedvr2 = make_safetensors_bytes({{"family", "seedvr2"}});
    const std::string unknown_fam = make_safetensors_bytes({{"family", "foobar"}});
    const std::string no_meta = make_safetensors_bytes({});
    const std::string h3_uri = to_data_uri("application/x-safetensors", h3);
    const std::string h3_octet = to_data_uri("application/octet-stream", h3_legacy);
    const std::string magi2_uri = to_data_uri("application/x-safetensors", magi2);

    const fs::path local_h3_1 = local_src.dir / "seg1.safetensors";
    const fs::path local_h3_2 = local_src.dir / "seg2.safetensors";
    write_bytes_file(local_h3_1, h3);
    write_bytes_file(local_h3_2, h3);

    int seen_calls = 0;
    engine::DecodeBuild last_build;
    serve::RenderBackend backend;
    backend.default_video_encode = {21, "yuv444p", "libx264", "slow"};
    backend.decode_latents = [&](const engine::DecodeBuild& b, const serve::RenderContext&) {
        ++seen_calls;
        last_build = b;
        write_bytes_file(b.output, "DECODED_BYTES");
        engine::DecodeSummary summary{};
        summary.family = "h3";
        summary.segments = static_cast<int>(b.inputs.size());
        summary.overlap_frames.push_back(5);
        summary.frames = 49;
        summary.width = 640;
        summary.height = 360;
        summary.fps = 24.0;
        summary.has_audio = true;
        summary.latent_only = (b.output.extension() == ".safetensors");
        summary.decode_ms = 12.5;
        summary.elapsed_ms = 15.0;
        return summary;
    };

    serve::ServerOptions cfg;
    cfg.work_dir = work.dir;
    cfg.allow_local_paths = false;
    cfg.max_body_mb = 2;
    cfg.api_key = "k-decode";
    serve::Server server(std::move(backend), cfg);
    server.start();
    const int port = server.port();

    const Header auth{"Authorization", "Bearer k-decode"};
    const Header ct_json{"Content-Type", "application/json"};
    const std::array<Header, 2> hdrs = {auth, ct_json};
    const std::string work_str = tela::parse::utf8_from_path(work.dir);

    auto expect_400_no_leak = [&](const std::string& body, std::string_view label,
                                  std::string_view expected_code = "") {
        const ClientResponse r =
            tela::serve_test::request(port, "POST", "/v1/videos/decode", hdrs, body);
        require(r.status == 400, std::string(label) + " expected 400, got " + std::to_string(r.status) +
                                     ": " + r.body);
        require(r.body.find(work_str) == std::string::npos,
                std::string(label) + " must not leak server work_dir path");
        if (!expected_code.empty()) {
            const nlohmann::json err = nlohmann::json::parse(r.body);
            require(err["error"]["code"] == std::string(expected_code),
                    std::string(label) + " expected error.code=" + std::string(expected_code) +
                        ", got " + err.dump());
        }
    };

    // Route basics & auth & 413
    require(tela::serve_test::request(port, "POST", "/v1/videos/decode",
                                      std::span<const Header>(&ct_json, 1), "{}")
                .status == 401,
            "missing auth -> 401");
    require(tela::serve_test::request(port, "GET", "/v1/videos/decode",
                                      std::span<const Header>(&auth, 1))
                .status == 405,
            "GET /v1/videos/decode -> 405");
    require(tela::serve_test::request(port, "DELETE", "/v1/videos/decode",
                                      std::span<const Header>(&auth, 1))
                .status == 405,
            "DELETE /v1/videos/decode -> 405");
    {
        OwnedSocket sock = OwnedSocket::connect(port, 5000);
        const std::string wire =
            "POST /v1/videos/decode HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Authorization: Bearer k-decode\r\n"
            "Content-Type: application/json\r\n"
            "Expect: 100-continue\r\n"
            "Content-Length: " +
            std::to_string((std::size_t{2} << 20) + 1024u) +
            "\r\nConnection: close\r\n\r\n";
        require(tela::serve_test::send_all(sock.get(), wire, 5000), "send oversized decode CL");
        const std::string head = tela::serve_test::recv_until(sock.get(), "\r\n\r\n", 5000);
        require(head.starts_with("HTTP/1.1 413 "), "oversized body -> 413");
    }

    // Removed aliases must be rejected with 400 unknown_parameter
    expect_400_no_leak(nlohmann::json{{"latents", {h3_uri}}}.dump(), "alias latents",
                       "unknown_parameter");
    expect_400_no_leak(nlohmann::json{{"latent", h3_uri}}.dump(), "alias latent",
                       "unknown_parameter");
    expect_400_no_leak(nlohmann::json{{"segment", h3_uri}}.dump(), "alias segment",
                       "unknown_parameter");
    expect_400_no_leak(nlohmann::json{{"segments", {h3_uri}}, {"format", "mp4"}}.dump(),
                       "alias format", "unknown_parameter");
    expect_400_no_leak(nlohmann::json{{"segments", {magi2_uri}}, {"options", {"fps=12.5"}}}.dump(),
                       "alias options", "unknown_parameter");
    expect_400_no_leak(
        nlohmann::json{{"segments", {{{"data", h3_uri}, {"filename", "s1.safetensors"}}}}}.dump(),
        "segment object filename rejected", "unknown_parameter");
    for (const char* mp_alias : {"latents", "latents[]", "latent", "segment", "format", "options",
                                 "options[]"}) {
        const std::array<MultipartPart, 2> mp_parts = {{
            {"segments", "s1.safetensors", "application/x-safetensors", h3},
            {mp_alias, "", "", "val"},
        }};
        const auto [ct, body] = tela::serve_test::build_multipart(mp_parts);
        const std::array<Header, 2> mp_hdrs = {auth, Header{"Content-Type", ct}};
        const ClientResponse r =
            tela::serve_test::request(port, "POST", "/v1/videos/decode", mp_hdrs, body);
        require(r.status == 400, std::string("multipart alias ") + mp_alias + " -> 400");
        require(nlohmann::json::parse(r.body)["error"]["code"] == "unknown_parameter",
                std::string("multipart alias ") + mp_alias + " -> unknown_parameter");
    }

    // Duplicate canonical parameters rejected in multipart
    {
        const std::array<MultipartPart, 3> dup_cases[] = {
            {{{"segments", "s1.safetensors", "application/x-safetensors", h3},
              {"output_format", "", "", "mp4"},
              {"output_format", "", "", "mov"}}},
            {{{"segments", "s1.safetensors", "application/x-safetensors", h3},
              {"overlap", "", "", "auto"},
              {"overlap", "", "", "5"}}},
            {{{"segments", "s1.safetensors", "application/x-safetensors", h3},
              {"overlaps", "", "", "[null]"},
              {"overlaps", "", "", "[null]"}}},
            {{{"segments", "s1.safetensors", "application/x-safetensors", magi2},
              {"fps", "", "", "25"},
              {"fps", "", "", "12.5"}}},
        };
        for (const auto& parts : dup_cases) {
            const auto [ct, body] = tela::serve_test::build_multipart(parts);
            const std::array<Header, 2> mp_hdrs = {auth, Header{"Content-Type", ct}};
            const ClientResponse r =
                tela::serve_test::request(port, "POST", "/v1/videos/decode", mp_hdrs, body);
            require(r.status == 400, "duplicate multipart param -> 400");
        }
    }

    // Bad input shapes
    expect_400_no_leak(R"({})", "missing segments");
    expect_400_no_leak(R"({"segments":[]})", "empty segments");
    expect_400_no_leak(R"({"segments":"not-an-array"})", "segments not array");
    expect_400_no_leak(nlohmann::json{{"segments", {h3_uri}}, {"unknown_key", 1}}.dump(),
                       "unknown top-level key", "unknown_parameter");
    expect_400_no_leak(
        nlohmann::json{{"segments", {{{"data", h3_uri}, {"bogus", 1}}}}}.dump(),
        "unknown segment object field", "unknown_parameter");
    expect_400_no_leak(nlohmann::json{{"segments", {""}}}.dump(), "empty segment string");
    expect_400_no_leak(nlohmann::json{{"segments", {"data:application/x-safetensors,abc"}}}.dump(),
                       "non-base64 data URI");
    expect_400_no_leak(
        nlohmann::json{{"segments", {tela::parse::utf8_from_path(local_h3_1)}}}.dump(),
        "local path rejected when allow_local_paths=false");

    // Safetensors header preflight (corrupt / 0-byte / truncated / missing meta / mixed / unsupported)
    expect_400_no_leak(
        nlohmann::json{{"segments", {to_data_uri("application/x-safetensors", "not-safetensors")}}}.dump(),
        "corrupt safetensors");
    expect_400_no_leak(
        nlohmann::json{{"segments", {to_data_uri("application/x-safetensors", "")}}}.dump(),
        "empty safetensors bytes");
    std::string trunc = h3;
    trunc.resize(12);
    expect_400_no_leak(
        nlohmann::json{{"segments", {to_data_uri("application/x-safetensors", trunc)}}}.dump(),
        "truncated safetensors");
    expect_400_no_leak(
        nlohmann::json{{"segments", {to_data_uri("application/x-safetensors", no_meta)}}}.dump(),
        "missing family metadata");
    expect_400_no_leak(
        nlohmann::json{{"segments", {to_data_uri("application/x-safetensors", unknown_fam)}}}.dump(),
        "unknown family");
    expect_400_no_leak(
        nlohmann::json{{"segments", {to_data_uri("application/x-safetensors", seedvr2)}}}.dump(),
        "unsupported known family");
    expect_400_no_leak(
        nlohmann::json{{"segments", {h3_uri, magi2_uri}}}.dump(), "mixed h3 and magi2");

    // Family segment limits (65 for H3, 257 for MAGI-2)
    {
        nlohmann::json arr = nlohmann::json::array();
        for (int i = 0; i < 65; ++i) arr.push_back(h3_uri);
        expect_400_no_leak(nlohmann::json{{"segments", arr}}.dump(), "h3 > 64 segments");
    }
    {
        nlohmann::json arr = nlohmann::json::array();
        for (int i = 0; i < 257; ++i) arr.push_back(magi2_uri);
        expect_400_no_leak(nlohmann::json{{"segments", arr}}.dump(), "magi2 > 256 segments");
    }

    // Overlap rules
    expect_400_no_leak(
        nlohmann::json{{"segments", {{{"data", h3_uri}, {"overlap", 5}}}}}.dump(),
        "overlap on segment 0");
    expect_400_no_leak(
        nlohmann::json{{"segments", {h3_uri}}, {"overlaps", {5}}}.dump(),
        "overlaps[0] non-null");
    expect_400_no_leak(
        nlohmann::json{{"segments", {h3_uri, h3_uri}}, {"overlaps", {nullptr}}}.dump(),
        "overlaps length mismatch");
    expect_400_no_leak(
        nlohmann::json{{"segments", {h3_uri, {{"data", h3_uri}, {"overlap", 5}}}},
                       {"overlaps", {nullptr, 22}}}
            .dump(),
        "conflicting overlaps and per-item overlap");
    expect_400_no_leak(
        nlohmann::json{{"segments", {h3_uri, h3_uri}}, {"overlap", 0}}.dump(), "overlap=0");
    expect_400_no_leak(
        nlohmann::json{{"segments", {h3_uri, h3_uri}}, {"overlap", -5}}.dump(), "overlap=-5");
    expect_400_no_leak(
        nlohmann::json{{"segments", {h3_uri, h3_uri}}, {"overlap", 5.5}}.dump(), "overlap float");
    expect_400_no_leak(
        nlohmann::json{{"segments", {h3_uri, h3_uri}}, {"overlap", true}}.dump(), "overlap bool");
    expect_400_no_leak(
        nlohmann::json{{"segments", {h3_uri, h3_uri}}, {"overlap", "bogus"}}.dump(),
        "overlap non-numeric string");

    // Output format & video_encode & fps
    expect_400_no_leak(nlohmann::json{{"segments", {h3_uri}}, {"output_format", "gif"}}.dump(),
                       "unsupported output_format");
    expect_400_no_leak(nlohmann::json{{"segments", {h3_uri}}, {"output_format", "webm"}}.dump(),
                       "webm rejected until VideoWriter supports VP8/VP9/AV1");
    expect_400_no_leak(nlohmann::json{{"segments", {h3_uri}}, {"crf", 52}}.dump(), "crf out of range");
    expect_400_no_leak(nlohmann::json{{"segments", {h3_uri}}, {"pix_fmt", "rgb24"}}.dump(),
                       "invalid pix_fmt");
    expect_400_no_leak(nlohmann::json{{"segments", {h3_uri}}, {"video_codec", "vp9"}}.dump(),
                       "invalid video_codec");
    expect_400_no_leak(nlohmann::json{{"segments", {h3_uri}}, {"fps", 25}}.dump(),
                       "fps rejected on h3");
    expect_400_no_leak(nlohmann::json{{"segments", {magi2_uri}}, {"fps", 30}}.dump(),
                       "fps=30 rejected on magi2");
    expect_400_no_leak(nlohmann::json{{"segments", {magi2_uri}}, {"fps", 0}}.dump(), "fps=0");
    expect_400_no_leak(nlohmann::json{{"segments", {magi2_uri}}, {"fps", true}}.dump(), "fps bool");

    // Duplicate JSON keys rejected by duplicate guards (manual raw JSON string)
    expect_400_no_leak(R"({"segments":[)" + nlohmann::json(h3_uri).dump() +
                           R"(],"output_format":"mp4","output_format":"mov"})",
                       "duplicate JSON output_format");
    expect_400_no_leak(R"({"segments":[)" + nlohmann::json(h3_uri).dump() +
                           R"(],"overlap":"auto","overlap":5})",
                       "duplicate JSON overlap");
    expect_400_no_leak(R"({"segments":[)" + nlohmann::json(magi2_uri).dump() +
                           R"(],"fps":25,"fps":12.5})",
                       "duplicate JSON fps");
    expect_400_no_leak(R"({"segments":[)" + nlohmann::json(h3_uri).dump() +
                           R"(,{"data":)" + nlohmann::json(h3_uri).dump() +
                           R"(,"overlap":5,"overlap":22}]})",
                       "duplicate JSON overlap inside segment object");

    // No temp .safetensors files leaked after all rejected requests
    require(count_files_with_ext(work.dir, ".safetensors") == 0,
            "rejected requests must not leave temp .safetensors files");
    require(seen_calls == 0, "no rejected request may reach decode_latents callback");

    // Valid canonical JSON request with legacy format-only H3, overlap fallback, and video_encode inheritance
    {
        const ClientResponse ok = tela::serve_test::request(
            port, "POST", "/v1/videos/decode", hdrs,
            nlohmann::json{
                {"segments",
                 {h3_uri, h3_octet, {{"data", h3_uri}, {"overlap", "auto"}}}},
                {"overlap", 22},
                {"overlaps", {nullptr, nullptr, nullptr}},
                {"crf", 16},
            }
                .dump());
        require(ok.status == 202,
                "valid JSON decode request must return 202, got " + std::to_string(ok.status) +
                    ": " + ok.body);
        const std::string vid = nlohmann::json::parse(ok.body)["id"].get<std::string>();
        const nlohmann::json done = wait_terminal_job(port, vid, std::span<const Header>(&auth, 1));
        require(done["status"] == "completed", "decode job completed");
        require(done["family"] == "h3" && done["segments"] == 3 &&
                    done["overlap_frames"] == nlohmann::json::array({5}) &&
                    done["has_audio"] == true && done["latent_only"] == false &&
                    done["output_format"] == "mp4" && done["size"] == "640x360" &&
                    done["frames"] == 49 && done["seconds"] == "2" &&
                    done["width"] == 640 && done["height"] == 360 &&
                    done["tela"]["decode_ms"] == 12.5,
                "decode meta_json fields merged into job response, got: " + done.dump());
        require(last_build.inputs.size() == 3, "3 inputs forwarded");
        require(last_build.inputs[0].overlap_frames == -1, "seg 0 overlap stays auto/-1");
        require(last_build.inputs[1].overlap_frames == 22, "seg 1 inherits global overlap=22");
        require(last_build.inputs[2].overlap_frames == -1,
                "seg 2 explicit 'auto' overrides global overlap");
        require(last_build.inputs[0].path.extension() == ".safetensors" &&
                    last_build.inputs[1].path.extension() == ".safetensors",
                "data URI inputs materialized with .safetensors extension");
        require(last_build.video_encode.crf == 16 &&
                    last_build.video_encode.pix_fmt == "yuv444p" &&
                    last_build.video_encode.codec == "libx264" &&
                    last_build.video_encode.preset == "slow",
                "per-request crf overrides while unset fields inherit server defaults");
        require(count_files_with_ext(work.dir, ".safetensors") == 0,
                "uploaded temp .safetensors deleted after job completion");
        require(server.jobs().stats().temp_bytes == 0, "temp_bytes returns to 0 after completion");
    }

    // Valid MAGI-2 with canonical top-level fps field
    {
        const ClientResponse ok = tela::serve_test::request(
            port, "POST", "/v1/videos/decode", hdrs,
            nlohmann::json{{"segments", {magi2_uri}}, {"fps", 12.5}}.dump());
        require(ok.status == 202, "magi2 top-level fps=12.5 -> 202");
        const std::string vid = nlohmann::json::parse(ok.body)["id"].get<std::string>();
        const nlohmann::json done = wait_terminal_job(port, vid, std::span<const Header>(&auth, 1));
        require(done["status"] == "completed", "magi2 decode completed");
        require(last_build.options.size() == 1 && last_build.options[0] == "fps=12.5",
                "fps=12.5 forwarded in options");
    }

    // Multipart upload forces .safetensors extension even when filename is s1.bin
    {
        const std::array<MultipartPart, 3> parts = {{
            {"segments[]", "s1.bin", "application/octet-stream", h3},
            {"segments[]", "s2.safetensors", "application/x-safetensors", h3},
            {"overlaps", "", "", "[null, 5]"},
        }};
        const auto [ct, body] = tela::serve_test::build_multipart(parts);
        const std::array<Header, 2> mp_hdrs = {auth, Header{"Content-Type", ct}};
        const ClientResponse r =
            tela::serve_test::request(port, "POST", "/v1/videos/decode", mp_hdrs, body);
        require(r.status == 202, "multipart segments[] upload -> 202");
        const std::string vid = nlohmann::json::parse(r.body)["id"].get<std::string>();
        const nlohmann::json done = wait_terminal_job(port, vid, std::span<const Header>(&auth, 1));
        require(done["status"] == "completed", "multipart decode completed");
        require(last_build.inputs.size() == 2 &&
                    last_build.inputs[0].path.extension() == ".safetensors" &&
                    last_build.inputs[1].path.extension() == ".safetensors" &&
                    last_build.inputs[1].overlap_frames == 5,
                "multipart uploads always materialize as .safetensors with overlaps applied");
    }

    server.stop();

    // allow_local_paths = true
    {
        engine::DecodeBuild lp_build;
        serve::RenderBackend lp_backend;
        lp_backend.decode_latents = [&](const engine::DecodeBuild& b, const serve::RenderContext&) {
            lp_build = b;
            write_bytes_file(b.output, "LP_OK");
            engine::DecodeSummary summary{};
            summary.family = "h3";
            summary.segments = static_cast<int>(b.inputs.size());
            return summary;
        };
        serve::ServerOptions lp_cfg;
        lp_cfg.allow_local_paths = true;
        serve::Server lp_srv(std::move(lp_backend), lp_cfg);
        lp_srv.start();
        const int lp_port = lp_srv.port();

        const std::string p1 = tela::parse::utf8_from_path(local_h3_1);
        const std::string p2 = tela::parse::utf8_from_path(local_h3_2) + ":overlap=5";
        const std::array<Header, 1> jhdr = {ct_json};
        require(tela::serve_test::request(
                    lp_port, "POST", "/v1/videos/decode", jhdr,
                    nlohmann::json{{"segments", {p1 + ":overlap=5", p2}}}.dump())
                    .status == 400,
                ":overlap= on segment 0 rejected");
        require(tela::serve_test::request(
                    lp_port, "POST", "/v1/videos/decode", jhdr,
                    nlohmann::json{{"segments", {p1, p2 + ":overlap=22"}}}.dump())
                    .status == 400,
                "duplicate :overlap= rejected");
        require(tela::serve_test::request(
                    lp_port, "POST", "/v1/videos/decode", jhdr,
                    nlohmann::json{{"segments", {p1, p1 + ":bogus=1"}}}.dump())
                    .status == 400,
                "unknown modifier rejected");
        require(tela::serve_test::request(
                    lp_port, "POST", "/v1/videos/decode", jhdr,
                    nlohmann::json{{"segments", {tela::parse::utf8_from_path(local_src.dir / "nope.safetensors")}}}.dump())
                    .status == 400,
                "missing local path rejected");
        require(tela::serve_test::request(
                    lp_port, "POST", "/v1/videos/decode", jhdr,
                    nlohmann::json{{"segments", {p1, {{"data", p2}, {"overlap", 22}}}}}.dump())
                    .status == 400,
                "duplicate overlap across :overlap= modifier and segment object rejected");

        const ClientResponse ok = tela::serve_test::request(
            lp_port, "POST", "/v1/videos/decode", jhdr,
            nlohmann::json{{"segments", {p1, p2}}}.dump());
        require(ok.status == 202, "local path with :overlap=5 accepted when allow_local_paths=true");
        const std::string vid = nlohmann::json::parse(ok.body)["id"].get<std::string>();
        require(wait_terminal_job(lp_port, vid)["status"] == "completed",
                "local path decode completed");
        require(lp_build.inputs.size() == 2 && lp_build.inputs[1].overlap_frames == 5,
                "local path overlap parsed");
        lp_srv.stop();
    }
}

void test_large_json_cap_honors_max_body_mb() {
    check::ScratchDir work("serve_decode_large_json_work");
    const std::string large_h3 =
        make_padded_safetensors_bytes({{"family", "h3"}, {"format", "tela_av_latent_v1"}},
                                      std::size_t{13} << 20);
    const std::string large_uri = to_data_uri("application/x-safetensors", large_h3);
    const std::string payload =
        nlohmann::json{{"segments", {large_uri}}, {"output_format", "safetensors"}}.dump();
    require(payload.size() > (std::size_t{16} << 20),
            "test JSON payload must exceed default 16 MiB parser cap");

    serve::RenderBackend backend;
    backend.decode_latents = [](const engine::DecodeBuild& b, const serve::RenderContext&) {
        write_bytes_file(b.output, "BIG_JSON_OK");
        engine::DecodeSummary summary{};
        summary.family = "h3";
        summary.segments = 1;
        summary.latent_only = true;
        return summary;
    };

    serve::ServerOptions cfg;
    cfg.work_dir = work.dir;
    cfg.max_body_mb = 24;
    serve::Server server(std::move(backend), cfg);
    server.start();
    const int port = server.port();
    const Header ct_json{"Content-Type", "application/json"};
    const std::array<Header, 1> hdrs = {ct_json};

    const ClientResponse r =
        tela::serve_test::request(port, "POST", "/v1/videos/decode", hdrs, payload);
    require(r.status == 202,
            "JSON decode body >16 MiB within max_body_mb must return 202, got " +
                std::to_string(r.status) + ": " + r.body);
    const std::string vid = nlohmann::json::parse(r.body)["id"].get<std::string>();
    require(wait_terminal_job(port, vid)["status"] == "completed",
            "large JSON decode job completed");
    require(count_files_with_ext(work.dir, ".safetensors") == 1 &&
                fs::exists(work.dir / (vid + ".safetensors")),
            "only the completed output .safetensors should remain after temp upload cleanup");
    require(server.jobs().stats().temp_bytes == 0, "temp_bytes is 0 after large job");
    server.stop();
}

void test_summary_fps_and_queued_metadata_and_model_parked() {
    check::ScratchDir work("serve_decode_meta_work");
    const std::string magi2 = make_safetensors_bytes({{"family", "magi2"}});
    const std::string magi2_uri = to_data_uri("application/x-safetensors", magi2);

    std::mutex mu;
    std::condition_variable cv;
    bool hold = true;
    bool entered = false;
    bool next_parks_model = false;
    double next_summary_fps = 12.5;
    int next_summary_frames = 25;
    bool saw_non_null_cancel = false;
    bool saw_non_null_parked_ptr = false;

    serve::RenderBackend backend;
    backend.decode_latents = [&](const engine::DecodeBuild& b, const serve::RenderContext& ctx) {
        saw_non_null_parked_ptr = (ctx.model_parked != nullptr);
        saw_non_null_cancel = (ctx.cancel != nullptr);
        {
            std::unique_lock lk(mu);
            if (hold) {
                entered = true;
                cv.notify_all();
                cv.wait(lk, [&] { return !hold || ctx.check_cancelled(); });
            }
        }
        if (next_parks_model && ctx.model_parked != nullptr) {
            ctx.model_parked->store(true, std::memory_order_release);
        }
        write_bytes_file(b.output, "META_OK");
        engine::DecodeSummary summary{};
        summary.family = "magi2";
        summary.segments = 1;
        summary.frames = next_summary_frames;
        summary.width = 512;
        summary.height = 512;
        summary.fps = next_summary_fps;
        summary.latent_only = (b.output.extension() == ".safetensors");
        return summary;
    };

    serve::ServerOptions cfg;
    cfg.work_dir = work.dir;
    cfg.initially_ready = true;
    serve::Server server(std::move(backend), cfg);
    server.start();
    const int port = server.port();
    const Header ct_json{"Content-Type", "application/json"};
    const std::array<Header, 1> hdrs = {ct_json};

    // 1. Queued/in-progress decode omits bogus size/seconds; no HTTP fps override, summary.fps=12.5 drives seconds
    const ClientResponse r1 = tela::serve_test::request(
        port, "POST", "/v1/videos/decode", hdrs,
        nlohmann::json{{"segments", {magi2_uri}}, {"output_format", "safetensors"}}.dump());
    require(r1.status == 202, "magi2 queued -> 202");
    const nlohmann::json queued_json = nlohmann::json::parse(r1.body);
    require(!queued_json.contains("size") && !queued_json.contains("seconds"),
            "queued decode JSON must omit bogus default size/seconds, got: " + queued_json.dump());
    const std::string vid1 = queued_json["id"].get<std::string>();

    {
        std::unique_lock lk(mu);
        require(cv.wait_for(lk, std::chrono::seconds(5), [&] { return entered; }),
                "decode did not enter worker");
    }
    const ClientResponse in_prog_res =
        tela::serve_test::request(port, "GET", "/v1/videos/" + vid1);
    require(in_prog_res.status == 200, "GET in-progress decode -> 200");
    const nlohmann::json in_prog_json = nlohmann::json::parse(in_prog_res.body);
    require(in_prog_json["status"] == "in_progress" &&
                !in_prog_json.contains("size") && !in_prog_json.contains("seconds"),
            "in_progress decode JSON must omit bogus default size/seconds, got: " +
                in_prog_json.dump());

    {
        std::lock_guard lk(mu);
        hold = false;
    }
    cv.notify_all();
    const nlohmann::json done1 = wait_terminal_job(port, vid1);
    require(done1["status"] == "completed", "magi2 decode 1 completed");
    require(done1["size"] == "512x512" && done1["seconds"] == "2",
            "summary.fps=12.5 with 25 frames must produce seconds=\"2\" even without HTTP fps "
            "override, got: " +
                done1.dump());
    require(saw_non_null_parked_ptr && saw_non_null_cancel,
            "RenderContext must provide non-null model_parked and cancel pointers");

    // 2. CPU-only decode that does not park leaves ModelPhase::ready
    require(server.model_phase() == serve::ModelPhase::ready,
            "CPU decode without parking must keep ModelPhase::ready");
    const nlohmann::json h_ready =
        nlohmann::json::parse(tela::serve_test::request(port, "GET", "/health").body);
    require(h_ready["vram_loaded"].get<bool>(), "/health reports vram_loaded=true while ready");

    // 3. GPU decode that sets *ctx.model_parked=true transitions ModelPhase::ready -> parked
    next_parks_model = true;
    next_summary_fps = 25.0;
    next_summary_frames = 25;
    const ClientResponse r2 = tela::serve_test::request(
        port, "POST", "/v1/videos/decode", hdrs,
        nlohmann::json{{"segments", {magi2_uri}}, {"output_format", "mp4"}}.dump());
    require(r2.status == 202, "gpu decode queued -> 202");
    const nlohmann::json done2 = wait_terminal_job(port, nlohmann::json::parse(r2.body)["id"]);
    require(done2["status"] == "completed" && done2["seconds"] == "1",
            "summary.fps=25 with 25 frames must produce seconds=\"1\", got: " + done2.dump());
    require(server.model_phase() == serve::ModelPhase::parked,
            "decode that parks engine must transition ModelPhase to parked");
    const nlohmann::json h_parked =
        nlohmann::json::parse(tela::serve_test::request(port, "GET", "/health").body);
    require(!h_parked["vram_loaded"].get<bool>(),
            "/health must report vram_loaded=false after decode parks engine");

    server.stop();
}

void test_output_formats_mime_variant_remix_and_phase_preservation() {
    check::ScratchDir work("serve_decode_fmt_work");
    const std::string h3 = make_safetensors_bytes({{"family", "h3"}, {"format", "tela_av_latent_v1"}});
    const std::string h3_uri = to_data_uri("application/x-safetensors", h3);

    serve::RenderBackend backend;
    backend.decode_latents = [](const engine::DecodeBuild& b, const serve::RenderContext&) {
        if (b.output.extension() == ".webp") {
            return engine::DecodeSummary{};
        }
        if (b.inputs.size() == 2) {
            throw tela::parse::ValidationError("overlap mismatch in test", "overlap");
        }
        write_bytes_file(b.output, "ART:" + b.output.extension().string());
        engine::DecodeSummary summary{};
        summary.family = "h3";
        summary.segments = 1;
        summary.latent_only = (b.output.extension() == ".safetensors");
        return summary;
    };

    serve::ServerOptions cfg;
    cfg.work_dir = work.dir;
    cfg.initially_ready = false;  // ModelPhase starts unloaded
    cfg.start_free = true;        // LifecycleGate stays open (like tela serve --start-free)
    serve::Server server(std::move(backend), cfg);
    server.start();
    const int port = server.port();
    const Header ct_json{"Content-Type", "application/json"};
    const std::array<Header, 1> hdrs = {ct_json};

    struct FmtCase {
        const char* fmt;
        const char* ext;
        const char* mime;
        bool is_video;
    };
    const std::array<FmtCase, 8> cases = {{
        {"mp4", ".mp4", "video/mp4", true},
        {"mov", ".mov", "video/quicktime", true},
        {"mkv", ".mkv", "video/x-matroska", true},
        {"avi", ".avi", "video/x-msvideo", true},
        {"png", ".png", "image/png", false},
        {"jpg", ".jpg", "image/jpeg", false},
        {"jpeg", ".jpeg", "image/jpeg", false},
        {"safetensors", ".safetensors", "application/x-safetensors", false},
    }};

    std::string st_vid;
    for (const FmtCase& c : cases) {
        const ClientResponse r = tela::serve_test::request(
            port, "POST", "/v1/videos/decode", hdrs,
            nlohmann::json{{"segments", {h3_uri}}, {"output_format", c.fmt}}.dump());
        require(r.status == 202, std::string("decode format ") + c.fmt + " -> 202, got " +
                                     std::to_string(r.status) + ": " + r.body);
        const std::string vid = nlohmann::json::parse(r.body)["id"].get<std::string>();
        require(wait_terminal_job(port, vid)["status"] == "completed",
                std::string("decode format ") + c.fmt + " completed");

        const ClientResponse dl =
            tela::serve_test::request(port, "GET", "/v1/videos/" + vid + "/content");
        require(dl.status == 200, std::string("content 200 for ") + c.fmt);
        require(dl.header("Content-Type") == c.mime,
                std::string("Content-Type mismatch for ") + c.fmt + ": " +
                    std::string(dl.header("Content-Type")));
        require(dl.header("Content-Disposition").find(vid + c.ext) != std::string::npos,
                std::string("Content-Disposition filename mismatch for ") + c.fmt);
        require(dl.body == std::string("ART:") + c.ext, "content body match");

        const ClientResponse var_res =
            tela::serve_test::request(port, "GET", "/v1/videos/" + vid + "/content?variant=video");
        require(var_res.status == (c.is_video ? 200 : 400),
                std::string("?variant=video status mismatch for ") + c.fmt);
        const ClientResponse var_bad =
            tela::serve_test::request(port, "GET", "/v1/videos/" + vid + "/content?variant=audio");
        require(var_bad.status == 400, "unknown ?variant=audio must return 400");

        if (!c.is_video) {
            const ClientResponse remix = tela::serve_test::request(
                port, "POST", "/v1/videos/" + vid + "/remix", hdrs, R"({"prompt":"again"})");
            require(remix.status == 400,
                    std::string("remix non-video artifact must return 400 for ") + c.fmt);
        }
        if (std::string_view(c.fmt) == "safetensors") st_vid = vid;
    }

    // Empty output artifact fails job cleanly
    {
        const ClientResponse r = tela::serve_test::request(
            port, "POST", "/v1/videos/decode", hdrs,
            nlohmann::json{{"segments", {h3_uri}}, {"output_format", "webp"}}.dump());
        require(r.status == 202, "empty output case queued");
        const std::string vid = nlohmann::json::parse(r.body)["id"].get<std::string>();
        require(wait_terminal_job(port, vid)["status"] == "failed",
                "empty output artifact must fail job instead of completing");
    }

    // ValidationError inside decode_latents reports invalid_request_error (not server_error)
    {
        const ClientResponse r = tela::serve_test::request(
            port, "POST", "/v1/videos/decode", hdrs,
            nlohmann::json{{"segments", {h3_uri, h3_uri}}, {"output_format", "safetensors"}}.dump());
        require(r.status == 202, "validation-fail decode -> 202");
        const std::string vid = nlohmann::json::parse(r.body)["id"].get<std::string>();
        const nlohmann::json val_done = wait_terminal_job(port, vid);
        require(val_done["status"] == "failed" &&
                    val_done["error"]["code"] == "invalid_request_error",
                "decode ValidationError must report invalid_request_error, got: " + val_done.dump());
    }

    // phase_ must remain unloaded (vram_loaded=false) throughout stateless decode
    const ClientResponse health = tela::serve_test::request(port, "GET", "/health");
    require(health.status == 200, "/health 200");
    const nlohmann::json hj = nlohmann::json::parse(health.body);
    require(!hj["vram_loaded"].get<bool>(),
            "stateless decode must not transition DiT model phase to ready");
    require(hj["status"] == "ok", "/health status ok after decode");
    require(server.model_phase() == serve::ModelPhase::unloaded,
            "model_phase must remain unloaded after stateless decode");

    // DELETE while pinned /content stream stays intact
    serve::ArtifactPin pin = server.jobs().pin_artifact(st_vid);
    require(static_cast<bool>(pin), "pin safetensors artifact");
    const fs::path st_path = pin.local_path();
    require(tela::serve_test::request(port, "DELETE", "/v1/videos/" + st_vid).status == 200,
            "DELETE pinned safetensors job -> 200");
    require(fs::exists(st_path), "pinned safetensors file survives DELETE until pin releases");
    pin.release();
    for (int i = 0; i < 200 && fs::exists(st_path); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    require(!fs::exists(st_path), "safetensors file unlinked after final pin release");

    server.stop();
}

void test_decode_cancel_serialization_and_work_cap() {
    check::ScratchDir work("serve_decode_conc_work");
    const std::string h3 = make_safetensors_bytes({{"family", "h3"}, {"format", "tela_av_latent_v1"}});
    const std::string h3_uri = to_data_uri("application/x-safetensors", h3);

    std::mutex mu;
    std::condition_variable cv;
    bool hold_dec = true;
    bool dec_entered = false;
    std::atomic<int> in_worker{0};
    std::atomic<int> max_in_worker{0};
    std::atomic<int> cancel_hook_calls{0};

    auto track = [&] {
        const int cur = in_worker.fetch_add(1, std::memory_order_acq_rel) + 1;
        int prev = max_in_worker.load(std::memory_order_acquire);
        while (cur > prev && !max_in_worker.compare_exchange_weak(prev, cur)) {
        }
    };

    serve::RenderBackend backend;
    backend.cancel_hook = [&] {
        cancel_hook_calls.fetch_add(1, std::memory_order_acq_rel);
        cv.notify_all();
    };
    backend.decode_latents = [&](const engine::DecodeBuild& b, const serve::RenderContext& ctx) {
        track();
        struct Leave {
            std::atomic<int>& c;
            ~Leave() { c.fetch_sub(1, std::memory_order_acq_rel); }
        } leave{in_worker};

        write_bytes_file(b.output, "PARTIAL");
        {
            std::unique_lock lk(mu);
            if (hold_dec) {
                dec_entered = true;
                cv.notify_all();
                while (hold_dec && !ctx.check_cancelled()) {
                    cv.wait_for(lk, std::chrono::milliseconds(5));
                }
            }
        }
        if (ctx.check_cancelled()) throw std::runtime_error("cancelled");
        write_bytes_file(b.output, std::string(16u, 'S'));
        engine::DecodeSummary summary{};
        summary.family = "h3";
        summary.segments = 1;
        summary.latent_only = true;
        return summary;
    };
    backend.render_video = [&](const serve::VideoRenderRequest& req, const serve::RenderContext&) {
        track();
        struct Leave {
            std::atomic<int>& c;
            ~Leave() { c.fetch_sub(1, std::memory_order_acq_rel); }
        } leave{in_worker};
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        write_bytes_file(req.output_path, "VID");
        return serve::VideoRenderResult{8, 64, 64, 1.0, 0.5, 0.2, 0.2, 0.1, false, {}};
    };

    serve::ServerOptions cfg;
    cfg.work_dir = work.dir;
    cfg.max_work_mb = 1;
    cfg.max_body_mb = 4;
    serve::Server server(std::move(backend), cfg);
    server.start();
    const int port = server.port();
    const Header ct_json{"Content-Type", "application/json"};
    const std::array<Header, 1> hdrs = {ct_json};

    // Cancel active decode via DELETE and verify cancel_hook fired
    const ClientResponse c1 = tela::serve_test::request(
        port, "POST", "/v1/videos/decode", hdrs,
        nlohmann::json{{"segments", {h3_uri}}, {"output_format", "safetensors"}}.dump());
    require(c1.status == 202, "cancel decode queued");
    const std::string cancel_id = nlohmann::json::parse(c1.body)["id"].get<std::string>();
    {
        std::unique_lock lk(mu);
        require(cv.wait_for(lk, std::chrono::seconds(5), [&] { return dec_entered; }),
                "decode did not enter");
    }
    require(server.jobs().stats().temp_bytes > 0, "active decode tracks uploaded temp_bytes");
    const ClientResponse del =
        tela::serve_test::request(port, "DELETE", "/v1/videos/" + cancel_id);
    require(del.status == 200, "DELETE active decode -> 200");
    require(cancel_hook_calls.load(std::memory_order_acquire) > 0,
            "DELETE active decode must invoke cancel_hook");
    {
        std::lock_guard lk(mu);
        hold_dec = false;
    }
    cv.notify_all();
    for (int i = 0; i < 200 && server.jobs().stats().in_progress > 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    for (int i = 0; i < 200 && count_files_with_ext(work.dir, ".safetensors") > 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    require(!fs::exists(work.dir / (cancel_id + ".safetensors")),
            "cancelled decode must unlink partial output");
    require(count_files_with_ext(work.dir, ".safetensors") == 0,
            "cancelled decode must clean temp uploads");
    require(server.jobs().stats().temp_bytes == 0, "cancelled decode clears temp_bytes");

    // Concurrent decode + render must serialize (max_in_worker == 1)
    const ClientResponse d1 = tela::serve_test::request(
        port, "POST", "/v1/videos/decode", hdrs,
        nlohmann::json{{"segments", {h3_uri}}, {"output_format", "safetensors"}}.dump());
    const ClientResponse v1 = tela::serve_test::request(
        port, "POST", "/v1/videos", hdrs, R"({"prompt":"seq"})");
    const ClientResponse d2 = tela::serve_test::request(
        port, "POST", "/v1/videos/decode", hdrs,
        nlohmann::json{{"segments", {h3_uri}}, {"output_format", "safetensors"}}.dump());
    require(d1.status == 202 && v1.status == 202 && d2.status == 202, "concurrent jobs queued");
    require(wait_terminal_job(port, nlohmann::json::parse(d1.body)["id"])["status"] == "completed",
            "d1 completed");
    require(wait_terminal_job(port, nlohmann::json::parse(v1.body)["id"])["status"] == "completed",
            "v1 completed");
    require(wait_terminal_job(port, nlohmann::json::parse(d2.body)["id"])["status"] == "completed",
            "d2 completed");
    require(max_in_worker.load() == 1, "decode and render must never execute concurrently");
    server.stop();

    // max_work_mb = 1 rejects oversized incoming upload temp_files and bounds queued temp_bytes
    {
        check::ScratchDir q_work("serve_decode_quota_work");
        std::mutex q_mu;
        std::condition_variable q_cv;
        bool q_hold = true;
        bool q_entered = false;
        const std::string seg_600k =
            make_padded_safetensors_bytes({{"family", "h3"}, {"format", "tela_av_latent_v1"}},
                                          std::size_t{600} << 10);
        const std::string seg_600k_uri = to_data_uri("application/x-safetensors", seg_600k);
        const std::string seg_1100k =
            make_padded_safetensors_bytes({{"family", "h3"}, {"format", "tela_av_latent_v1"}},
                                          std::size_t{1100} << 10);
        const std::string seg_1100k_uri = to_data_uri("application/x-safetensors", seg_1100k);

        serve::RenderBackend q_backend;
        q_backend.decode_latents = [&](const engine::DecodeBuild& b,
                                       const serve::RenderContext& ctx) {
            {
                std::unique_lock lk(q_mu);
                if (q_hold) {
                    q_entered = true;
                    q_cv.notify_all();
                    q_cv.wait(lk, [&] { return !q_hold || ctx.check_cancelled(); });
                }
            }
            write_bytes_file(b.output, std::string(16u, 'Q'));
            engine::DecodeSummary summary{};
            summary.family = "h3";
            summary.segments = 1;
            summary.latent_only = true;
            return summary;
        };
        serve::ServerOptions q_cfg;
        q_cfg.work_dir = q_work.dir;
        q_cfg.max_work_mb = 1;
        q_cfg.max_body_mb = 4;
        serve::Server q_server(std::move(q_backend), q_cfg);
        q_server.start();
        const int q_port = q_server.port();

        // Single upload > max_work_mb rejected with 503 and temp file cleaned
        const ClientResponse over = tela::serve_test::request(
            q_port, "POST", "/v1/videos/decode", hdrs,
            nlohmann::json{{"segments", {seg_1100k_uri}}, {"output_format", "safetensors"}}.dump());
        require(over.status == 503,
                "single upload exceeding max_work_mb must return 503, got " +
                    std::to_string(over.status));
        require(count_files_with_ext(q_work.dir, ".safetensors") == 0,
                "rejected >max_work_mb upload must clean temp file");
        require(q_server.jobs().stats().temp_bytes == 0, "temp_bytes stays 0 after 503 rejection");

        // Hold one 600 KiB upload active; a second 600 KiB upload exceeds 1 MiB combined -> 503
        const ClientResponse first = tela::serve_test::request(
            q_port, "POST", "/v1/videos/decode", hdrs,
            nlohmann::json{{"segments", {seg_600k_uri}}, {"output_format", "safetensors"}}.dump());
        require(first.status == 202, "first 600 KiB upload admitted under 1 MiB cap");
        const std::string first_id = nlohmann::json::parse(first.body)["id"].get<std::string>();
        {
            std::unique_lock lk(q_mu);
            require(q_cv.wait_for(lk, std::chrono::seconds(5), [&] { return q_entered; }),
                    "first 600 KiB job did not enter worker");
        }
        require(q_server.jobs().stats().temp_bytes == (std::size_t{600} << 10),
                "temp_bytes tracks exact 600 KiB active upload");
        const ClientResponse second = tela::serve_test::request(
            q_port, "POST", "/v1/videos/decode", hdrs,
            nlohmann::json{{"segments", {seg_600k_uri}}, {"output_format", "safetensors"}}.dump());
        require(second.status == 503,
                "combined 1200 KiB queued uploads exceeding 1 MiB cap must return 503, got " +
                    std::to_string(second.status));
        require(q_server.jobs().stats().temp_bytes == (std::size_t{600} << 10),
                "rejected second upload does not leak temp_bytes");
        require(count_files_with_ext(q_work.dir, ".safetensors") == 1,
                "only first upload temp file remains after second 503");

        {
            std::lock_guard lk(q_mu);
            q_hold = false;
        }
        q_cv.notify_all();
        require(wait_terminal_job(q_port, first_id)["status"] == "completed",
                "first 600 KiB job completed");
        require(q_server.jobs().stats().temp_bytes == 0,
                "temp_bytes returns to 0 after 600 KiB job completes");
        require(count_files_with_ext(q_work.dir, ".safetensors") == 1,
                "only final artifact remains after temp upload cleanup");
        q_server.stop();
    }

    // max_work_mb = 1 evicts older completed 700 KiB decode artifacts
    serve::RenderBackend big_backend;
    big_backend.decode_latents = [&](const engine::DecodeBuild& b, const serve::RenderContext&) {
        write_bytes_file(b.output, std::string(700u << 10, 'B'));
        engine::DecodeSummary summary{};
        summary.family = "h3";
        summary.segments = 1;
        summary.latent_only = true;
        return summary;
    };
    serve::ServerOptions big_cfg;
    big_cfg.work_dir = work.dir;
    big_cfg.max_work_mb = 1;
    serve::Server big_server(std::move(big_backend), big_cfg);
    big_server.start();
    const int big_port = big_server.port();
    const ClientResponse b1 = tela::serve_test::request(
        big_port, "POST", "/v1/videos/decode", hdrs,
        nlohmann::json{{"segments", {h3_uri}}, {"output_format", "safetensors"}}.dump());
    require(b1.status == 202, "b1 queued");
    require(wait_terminal_job(big_port, nlohmann::json::parse(b1.body)["id"])["status"] ==
                "completed",
            "b1 completed");
    const ClientResponse b2 = tela::serve_test::request(
        big_port, "POST", "/v1/videos/decode", hdrs,
        nlohmann::json{{"segments", {h3_uri}}, {"output_format", "safetensors"}}.dump());
    require(b2.status == 202, "b2 queued");
    require(wait_terminal_job(big_port, nlohmann::json::parse(b2.body)["id"])["status"] ==
                "completed",
            "b2 completed");
    require(big_server.jobs().stats().total_work_bytes() <= (std::size_t{1} << 20),
            "max_work_mb must bound completed decode artifacts");
    big_server.stop();
}

}  // namespace

int main() {
    return check::run("serve_decode", [] {
        test_decode_unset_returns_501();
        test_decode_validation_matrix_and_no_path_leak();
        test_large_json_cap_honors_max_body_mb();
        test_summary_fps_and_queued_metadata_and_model_parked();
        test_output_formats_mime_variant_remix_and_phase_preservation();
        test_decode_cancel_serialization_and_work_cap();
    });
}
