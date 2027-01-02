#include "serve/http.h"

#include "core/fetch.h"
#include "core/parse.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace tela::serve {
namespace {

namespace fs = std::filesystem;

constexpr double k_default_video_fps = 24.0;

std::size_t max_supported_segments() noexcept {
    std::size_t max_segments = 0;
    for (const engine::Family& family : engine::families()) {
        if (!family.decode_spec.supported && !family.decode_latents) continue;
        max_segments = std::max(max_segments, family.decode_spec.max_segments);
    }
    return max_segments;
}

std::string normalize_decode_output_format(std::string_view raw) {
    const std::string lower = parse::ascii_lower(parse::trim(raw));
    if (lower == "webm") {
        throw cli::BadRequest(
            "output_format 'webm' is not supported because the video encoder currently only emits "
            "H.264 (use mp4, mov, mkv, or avi)",
            "output_format");
    }
    if (lower == "mp4" || lower == "mov" || lower == "mkv" || lower == "avi" ||
        lower == "png" || lower == "jpg" || lower == "jpeg" || lower == "webp" ||
        lower == "safetensors") {
        return "." + lower;
    }
    throw cli::BadRequest(
        "unsupported output_format '" + std::string(parse::trim(raw)) +
            "' (expected mp4, mov, mkv, avi, png, jpg, jpeg, webp, or safetensors)",
        "output_format");
}

int parse_decode_overlap_json(const nlohmann::json& value, std::string_view param) {
    if (value.is_string()) {
        return cli::parse_decode_overlap_value(param, value.get<std::string>());
    }
    if (value.is_number_integer() && !value.is_boolean()) {
        if (value.is_number_unsigned()) {
            const std::uint64_t unsigned_value = value.get<std::uint64_t>();
            if (unsigned_value == 0 ||
                unsigned_value > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
                throw cli::BadRequest("'" + std::string(param) + "' must be a positive integer",
                                      std::string(param));
            }
            return static_cast<int>(unsigned_value);
        }
        const std::int64_t signed_value = value.get<std::int64_t>();
        if (signed_value <= 0 ||
            signed_value > static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
            throw cli::BadRequest("'" + std::string(param) + "' must be a positive integer",
                                  std::string(param));
        }
        return static_cast<int>(signed_value);
    }
    throw cli::BadRequest("'" + std::string(param) + "' must be 'auto' or a positive integer",
                          std::string(param));
}

double parse_decode_fps_string(std::string_view raw) {
    const std::string trimmed = std::string(parse::trim(raw));
    if (trimmed.empty()) throw cli::BadRequest("'fps' must not be empty", "fps");
    const double value = parse::number<double>("fps", raw, trimmed);
    if (!std::isfinite(value) || value <= 0.0) {
        throw cli::BadRequest("'fps' must be a positive finite number", "fps");
    }
    return value;
}

double parse_decode_fps_json(const nlohmann::json& value) {
    if (value.is_number() && !value.is_boolean()) {
        const double number_value = value.get<double>();
        if (!std::isfinite(number_value) || number_value <= 0.0) {
            throw cli::BadRequest("'fps' must be a positive finite number", "fps");
        }
        return number_value;
    }
    if (value.is_string()) return parse_decode_fps_string(value.get<std::string>());
    throw cli::BadRequest("'fps' must be a positive finite number", "fps");
}

engine::DecodeLatentInput resolve_latent_segment_string(const cli::MediaResolver& resolver,
                                                        std::string_view raw,
                                                        std::size_t segment_index,
                                                        bool allow_local_paths,
                                                        bool& has_explicit_overlap) {
    has_explicit_overlap = false;
    if (raw.empty()) {
        throw cli::BadRequest("'segments' entry must not be empty", "segments");
    }
    if (raw.starts_with("data:")) {
        const std::size_t comma = raw.find(',');
        if (comma == std::string_view::npos) {
            throw cli::BadRequest("malformed data URI for 'segments'", "segments");
        }
        const std::string_view meta = raw.substr(5, comma - 5);
        if (parse::ascii_lower(meta).find(";base64") == std::string_view::npos) {
            throw cli::BadRequest("data URI for 'segments' must use ;base64", "segments");
        }
        const std::string decoded = cli::base64::decode(raw.substr(comma + 1));
        engine::DecodeLatentInput input;
        input.path = parse::path_from_utf8(
            resolver.materialize_upload("segments", decoded, {}, meta, ".safetensors", true));
        return input;
    }
    if (!allow_local_paths) {
        throw cli::BadRequest(
            "local file paths are not allowed over HTTP for 'segments'; use multipart upload or data URI",
            "segments", 400, "invalid_value");
    }
    engine::DecodeLatentInput input =
        cli::parse_decode_input(raw, segment_index, has_explicit_overlap);
    std::error_code ec;
    if (!fs::is_regular_file(input.path, ec) || ec) {
        throw cli::BadRequest("latent segment file not found or not a regular file", "segments");
    }
    return input;
}

void parse_decode_overlaps_array(const nlohmann::json& array,
                                 std::vector<std::optional<int>>& overlaps_out) {
    if (!array.is_array()) {
        throw cli::BadRequest("'overlaps' must be an array", "overlaps");
    }
    overlaps_out.clear();
    overlaps_out.reserve(array.size());
    for (std::size_t index = 0; index < array.size(); ++index) {
        if (array[index].is_null()) {
            overlaps_out.push_back(std::nullopt);
            continue;
        }
        if (index == 0) {
            throw cli::BadRequest("overlaps[0] must be null (no overlap before segment 0)",
                                  "overlaps");
        }
        overlaps_out.push_back(parse_decode_overlap_json(array[index], "overlaps"));
    }
}

void enforce_decode_segment_cap(std::size_t segment_count, std::size_t max_segments) {
    if (max_segments > 0 && segment_count > max_segments) {
        throw cli::BadRequest(
            std::format("at most {} latent segments are supported, got {}", max_segments,
                        segment_count),
            "segments");
    }
}

struct StrictJsonBuilder : nlohmann::json_sax<nlohmann::json> {
    struct Frame {
        nlohmann::json* container = nullptr;
        std::string pending_key;
        std::unordered_set<std::string> seen_keys;
        bool is_object = false;
    };

    explicit StrictJsonBuilder(int max_depth_in) : max_depth(max_depth_in) {}

    int max_depth = parse::k_default_max_json_depth;
    nlohmann::json root;
    std::vector<Frame> stack;
    std::optional<std::string> duplicate_key;
    bool depth_exceeded = false;
    bool has_parse_error = false;

    nlohmann::json* attach(nlohmann::json value) {
        if (stack.empty()) {
            root = std::move(value);
            return &root;
        }
        Frame& top = stack.back();
        if (top.is_object) {
            auto [iter, inserted] =
                top.container->emplace(std::move(top.pending_key), std::move(value));
            (void)inserted;
            return &iter.value();
        }
        top.container->push_back(std::move(value));
        return &top.container->back();
    }

    bool null() override { return attach(nullptr) != nullptr; }
    bool boolean(bool value) override { return attach(value) != nullptr; }
    bool number_integer(number_integer_t value) override { return attach(value) != nullptr; }
    bool number_unsigned(number_unsigned_t value) override { return attach(value) != nullptr; }
    bool number_float(number_float_t value, const string_t&) override {
        return attach(value) != nullptr;
    }
    bool string(string_t& value) override { return attach(std::move(value)) != nullptr; }
    bool binary(binary_t& value) override { return attach(std::move(value)) != nullptr; }

    bool start_object(std::size_t) override {
        if (static_cast<int>(stack.size()) + 1 > max_depth) {
            depth_exceeded = true;
            return false;
        }
        nlohmann::json* slot = attach(nlohmann::json::object());
        stack.push_back(Frame{slot, {}, {}, true});
        return true;
    }

    bool key(string_t& value) override {
        if (stack.empty() || !stack.back().is_object) {
            has_parse_error = true;
            return false;
        }
        if (!stack.back().seen_keys.insert(value).second) {
            duplicate_key = value;
            return false;
        }
        stack.back().pending_key = std::move(value);
        return true;
    }

    bool end_object() override {
        if (stack.empty() || !stack.back().is_object) {
            has_parse_error = true;
            return false;
        }
        stack.pop_back();
        return true;
    }

    bool start_array(std::size_t) override {
        if (static_cast<int>(stack.size()) + 1 > max_depth) {
            depth_exceeded = true;
            return false;
        }
        nlohmann::json* slot = attach(nlohmann::json::array());
        stack.push_back(Frame{slot, {}, {}, false});
        return true;
    }

    bool end_array() override {
        if (stack.empty() || stack.back().is_object) {
            has_parse_error = true;
            return false;
        }
        stack.pop_back();
        return true;
    }

    bool parse_error(std::size_t, const std::string&, const nlohmann::detail::exception&) override {
        has_parse_error = true;
        return false;
    }
};

nlohmann::json parse_decode_json_object(std::string_view raw, std::size_t max_bytes) {
    if (raw.size() > max_bytes) {
        throw parse::ValidationError("json payload exceeds max_bytes limit", "json");
    }
    StrictJsonBuilder builder(parse::k_default_max_json_depth);
    const bool ok = nlohmann::json::sax_parse(raw.data(), raw.data() + raw.size(), &builder);
    if (builder.duplicate_key.has_value()) {
        throw cli::BadRequest("duplicate '" + *builder.duplicate_key + "' parameter",
                              *builder.duplicate_key);
    }
    if (builder.depth_exceeded) {
        throw parse::ValidationError("json nesting exceeds max_depth limit", "json");
    }
    if (!ok || builder.has_parse_error) {
        throw parse::ValidationError("malformed json", "json");
    }
    if (!builder.root.is_object()) {
        throw parse::ValidationError("JSON body must be an object", "json");
    }
    return std::move(builder.root);
}

}  // namespace

void Server::on_videos_decode(const HttpRequest& req, AsyncResponseHandle handle,
                              std::string_view req_id, Clock::SteadyPoint t0) {
    const fetch::ScopedOffline no_remote_fetch;

    RequestPin pin = admit_or_reject_503(req, handle, RouteId::videos_decode, req_id, t0);
    if (!pin) return;

    if (!router_.backend().decode_latents) {
        finish_async(req, handle, RouteId::videos_decode,
                     fail(501, "latent decode backend is not configured", {}, "not_implemented"),
                     req_id, t0);
        return;
    }

    cli::ScopedTempFiles temps;
    const cli::MediaResolver resolver = make_media_resolver(temps);
    const std::size_t pre_probe_segment_cap = max_supported_segments();

    engine::DecodeBuild build;
    build.video_encode = router_.backend().default_video_encode;
    std::vector<bool> explicit_overlap;
    std::optional<int> default_overlap;
    std::optional<std::vector<std::optional<int>>> overlaps_array;
    std::string output_extension = ".mp4";
    bool has_output_format = false;
    std::optional<double> requested_fps;

    if (is_multipart_request(req)) {
        const MultipartResult multipart = MultipartForm::parse(req.header("Content-Type"), req.body);
        if (!multipart.ok) throw ServeError(multipart.status, multipart.error);

        for (const MultipartPart& part : multipart.form.parts()) {
            const std::string normalized_name = parse::ascii_lower(part.name);
            if (normalized_name == "segments" || normalized_name == "segments[]") {
                enforce_decode_segment_cap(build.inputs.size() + 1, pre_probe_segment_cap);
                const std::size_t segment_index = build.inputs.size();
                if (part.is_binary() || !part.filename.empty()) {
                    engine::DecodeLatentInput input;
                    input.path = parse::path_from_utf8(resolver.materialize_upload(
                        "segments", part.bytes(), part.filename, part.content_type, ".safetensors",
                        true));
                    build.inputs.push_back(std::move(input));
                    explicit_overlap.push_back(false);
                } else {
                    bool has_explicit_overlap = false;
                    build.inputs.push_back(resolve_latent_segment_string(
                        resolver, part.bytes(), segment_index, config_.allow_local_paths,
                        has_explicit_overlap));
                    explicit_overlap.push_back(has_explicit_overlap);
                }
            } else if (normalized_name == "output_format") {
                if (has_output_format) {
                    throw cli::BadRequest("duplicate 'output_format' parameter", "output_format");
                }
                has_output_format = true;
                output_extension = normalize_decode_output_format(part.bytes());
            } else if (normalized_name == "overlap") {
                if (default_overlap.has_value()) {
                    throw cli::BadRequest("duplicate 'overlap' parameter", "overlap");
                }
                default_overlap = cli::parse_decode_overlap_value("overlap", part.bytes());
            } else if (normalized_name == "overlaps") {
                if (overlaps_array.has_value()) {
                    throw cli::BadRequest("duplicate 'overlaps' parameter", "overlaps");
                }
                nlohmann::json array;
                try {
                    array = parse::json_checked(part.bytes());
                } catch (const std::exception& err) {
                    throw cli::BadRequest(std::string("invalid JSON in 'overlaps': ") + err.what(),
                                          "overlaps");
                }
                std::vector<std::optional<int>> parsed_overlaps;
                parse_decode_overlaps_array(array, parsed_overlaps);
                overlaps_array = std::move(parsed_overlaps);
            } else if (normalized_name == "fps") {
                if (requested_fps.has_value()) {
                    throw cli::BadRequest("duplicate 'fps' parameter", "fps");
                }
                requested_fps = parse_decode_fps_string(part.bytes());
            } else if (normalized_name == "crf") {
                build.video_encode.crf = parse_int_range(part.bytes(), "crf", 0, 51);
            } else if (normalized_name == "pix_fmt") {
                build.video_encode.pix_fmt = std::string(parse::trim(part.bytes()));
            } else if (normalized_name == "video_codec") {
                build.video_encode.codec = std::string(parse::trim(part.bytes()));
            } else if (normalized_name == "video_preset") {
                build.video_encode.preset = std::string(parse::trim(part.bytes()));
            } else {
                throw cli::BadRequest("unknown parameter '" + part.name + "'", part.name, 400,
                                      "unknown_parameter");
            }
        }
    } else {
        const std::size_t max_json_bytes =
            (config_.max_body_mb > (std::numeric_limits<std::size_t>::max() >> 20))
                ? std::numeric_limits<std::size_t>::max()
                : (std::max<std::size_t>(1, config_.max_body_mb) << 20);
        nlohmann::json body = parse_decode_json_object(req.body, max_json_bytes);
        for (const auto& [key, value] : body.items()) {
            if (key == "segments") {
                if (value.is_null()) continue;
                if (!value.is_array()) {
                    throw cli::BadRequest("'segments' must be an array", "segments");
                }
                enforce_decode_segment_cap(value.size(), pre_probe_segment_cap);
                build.inputs.reserve(value.size());
                explicit_overlap.reserve(value.size());
                for (std::size_t segment_index = 0; segment_index < value.size(); ++segment_index) {
                    const auto& item = value[segment_index];
                    if (item.is_string()) {
                        bool has_explicit_overlap = false;
                        build.inputs.push_back(resolve_latent_segment_string(
                            resolver, item.get<std::string>(), segment_index,
                            config_.allow_local_paths, has_explicit_overlap));
                        explicit_overlap.push_back(has_explicit_overlap);
                    } else if (item.is_object()) {
                        for (const auto& [item_key, _] : item.items()) {
                            if (item_key != "data" && item_key != "overlap") {
                                throw cli::BadRequest(
                                    "unknown field '" + item_key + "' in segment object",
                                    "segments", 400, "unknown_parameter");
                            }
                        }
                        if (!item.contains("data") || !item["data"].is_string()) {
                            throw cli::BadRequest("segment object requires string 'data'",
                                                  "segments");
                        }
                        bool has_explicit_overlap = false;
                        engine::DecodeLatentInput input = resolve_latent_segment_string(
                            resolver, item["data"].get<std::string>(), segment_index,
                            config_.allow_local_paths, has_explicit_overlap);
                        if (item.contains("overlap") && !item["overlap"].is_null()) {
                            if (segment_index == 0) {
                                throw cli::BadRequest(
                                    "overlap is not allowed on the first segment", "overlap");
                            }
                            if (has_explicit_overlap) {
                                throw cli::BadRequest(
                                    "duplicate overlap specified on segment object", "overlap");
                            }
                            has_explicit_overlap = true;
                            input.overlap_frames =
                                parse_decode_overlap_json(item["overlap"], "overlap");
                        }
                        build.inputs.push_back(std::move(input));
                        explicit_overlap.push_back(has_explicit_overlap);
                    } else {
                        throw cli::BadRequest("'segments' entries must be strings or objects",
                                              "segments");
                    }
                }
            } else if (key == "output_format") {
                if (value.is_null()) continue;
                if (has_output_format) {
                    throw cli::BadRequest("duplicate 'output_format' parameter", "output_format");
                }
                if (!value.is_string()) {
                    throw cli::BadRequest("'output_format' must be a string", "output_format");
                }
                has_output_format = true;
                output_extension = normalize_decode_output_format(value.get<std::string>());
            } else if (key == "overlap") {
                if (value.is_null()) continue;
                if (default_overlap.has_value()) {
                    throw cli::BadRequest("duplicate 'overlap' parameter", "overlap");
                }
                default_overlap = parse_decode_overlap_json(value, "overlap");
            } else if (key == "overlaps") {
                if (value.is_null()) continue;
                if (overlaps_array.has_value()) {
                    throw cli::BadRequest("duplicate 'overlaps' parameter", "overlaps");
                }
                std::vector<std::optional<int>> parsed_overlaps;
                parse_decode_overlaps_array(value, parsed_overlaps);
                overlaps_array = std::move(parsed_overlaps);
            } else if (key == "fps") {
                if (value.is_null()) continue;
                if (requested_fps.has_value()) {
                    throw cli::BadRequest("duplicate 'fps' parameter", "fps");
                }
                requested_fps = parse_decode_fps_json(value);
            } else if (key == "crf") {
                if (value.is_null()) continue;
                build.video_encode.crf = parse_json_int_range(value, "crf", 0, 51);
            } else if (key == "pix_fmt") {
                if (value.is_null()) continue;
                if (!value.is_string()) {
                    throw cli::BadRequest("'pix_fmt' must be a string", "pix_fmt");
                }
                build.video_encode.pix_fmt = std::string(parse::trim(value.get<std::string>()));
            } else if (key == "video_codec") {
                if (value.is_null()) continue;
                if (!value.is_string()) {
                    throw cli::BadRequest("'video_codec' must be a string", "video_codec");
                }
                build.video_encode.codec = std::string(parse::trim(value.get<std::string>()));
            } else if (key == "video_preset") {
                if (value.is_null()) continue;
                if (!value.is_string()) {
                    throw cli::BadRequest("'video_preset' must be a string", "video_preset");
                }
                build.video_encode.preset = std::string(parse::trim(value.get<std::string>()));
            } else {
                throw cli::BadRequest("unknown parameter '" + key + "'", key, 400,
                                      "unknown_parameter");
            }
        }
    }

    if (build.inputs.empty()) {
        throw cli::BadRequest("missing required 'segments' (at least one latent .safetensors input)",
                              "segments");
    }
    if (overlaps_array.has_value()) {
        if (overlaps_array->size() != build.inputs.size()) {
            throw cli::BadRequest(
                std::format("'overlaps' length ({}) must match 'segments' length ({})",
                            overlaps_array->size(), build.inputs.size()),
                "overlaps");
        }
        for (std::size_t segment_index = 1; segment_index < build.inputs.size(); ++segment_index) {
            if (!(*overlaps_array)[segment_index].has_value()) continue;
            if (explicit_overlap[segment_index]) {
                throw cli::BadRequest(
                    "pass per-segment overlap via either 'overlaps' or segment object/modifier, not both",
                    "overlaps");
            }
            explicit_overlap[segment_index] = true;
            build.inputs[segment_index].overlap_frames = *(*overlaps_array)[segment_index];
        }
    }
    if (default_overlap.has_value() && *default_overlap >= 0) {
        for (std::size_t segment_index = 1; segment_index < build.inputs.size(); ++segment_index) {
            if (!explicit_overlap[segment_index]) {
                build.inputs[segment_index].overlap_frames = *default_overlap;
            }
        }
    }

    try {
        engine::validate_video_encode(build.video_encode);
    } catch (const std::exception& err) {
        throw cli::BadRequest(err.what(), "video_encode");
    }

    engine::DecodeProbe probe;
    try {
        probe = engine::probe_decode_segments(build.inputs, engine::families(), true, false);
    } catch (const parse::ValidationError& err) {
        throw cli::BadRequest(err.what(), "segments");
    }
    const engine::DecodeSpec& decode_spec = probe.family->decode_spec;
    const std::span<const double> fps_choices = decode_spec.fps_choices();
    if (requested_fps.has_value()) {
        if (fps_choices.empty()) {
            throw cli::BadRequest(
                std::format("'fps' is not supported for '{}' latent decode", probe.family_name),
                "fps");
        }
        const bool fps_ok =
            std::any_of(fps_choices.begin(), fps_choices.end(), [&](double allowed_fps) {
                return std::abs(*requested_fps - allowed_fps) < 1e-6;
            });
        if (!fps_ok) {
            std::string allowed_list;
            for (std::size_t fps_index = 0; fps_index < fps_choices.size(); ++fps_index) {
                if (fps_index > 0) allowed_list += ", ";
                allowed_list += std::format("{:g}", fps_choices[fps_index]);
            }
            throw cli::BadRequest(
                std::format("'fps' must be one of [{}] for '{}' latent decode", allowed_list,
                            probe.family_name),
                "fps");
        }
        build.options.push_back("fps=" + std::format("{:g}", *requested_fps));
    }

    JobSpec job;
    job.id = next_id("vid");
    job.model = router_.default_model();
    job.fps = requested_fps.value_or(
        decode_spec.default_fps > 0.0 ? decode_spec.default_fps : k_default_video_fps);
    job.seconds = 0.0;
    job.output_path = work_dir_ / parse::path_from_utf8(job.id + output_extension);
    build.output = job.output_path;
    job.decode_build = std::move(build);
    for (fs::path& path : temps.paths) job.temp_files.push(std::move(path));
    temps.paths.clear();

    const std::optional<JobSnapshot> queued = router_.enqueue_video(std::move(job));
    if (!queued.has_value()) {
        metrics_.record_rejection(RejectReason::queue_full);
        finish_async(req, handle, RouteId::videos_decode,
                     fail(503, "video job queue is full", {{"Retry-After", "5"}},
                          "service_unavailable"),
                     req_id, t0);
        return;
    }
    finish_async(req, handle, RouteId::videos_decode,
                 json_response(202, format_video_job_json(*queued)), req_id, t0);
}

}  // namespace tela::serve
