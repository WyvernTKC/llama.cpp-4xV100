#include "server-mcp-http.h"

#include "log.h"

#include <algorithm>
#include <cctype>
#include <ctime>
#include <random>

namespace mcp_http {

// MCP over streamable HTTP, spec revisions this endpoint speaks (newest first)
static const char * k_protocol_versions[] = { "2025-06-18", "2025-03-26", "2024-11-05" };

std::string local_time(const char * fmt) {
    const std::time_t t = std::time(nullptr);
    std::tm tm {};
#ifdef _WIN32
    localtime_s(&tm, &t);
#else
    localtime_r(&t, &tm);
#endif
    char buf[64];
    std::strftime(buf, sizeof(buf), fmt, &tm);
    return buf;
}

std::string trim(const std::string & s) {
    const size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) {
        return "";
    }
    const size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

// cut at a character boundary of UTF-8 text
std::string utf8_prefix(const std::string & s, size_t max_bytes) {
    if (s.size() <= max_bytes) {
        return s;
    }
    size_t n = max_bytes;
    while (n > 0 && ((uint8_t) s[n] & 0xC0) == 0x80) {
        n--;
    }
    return s.substr(0, n);
}

std::string file_slug(const std::string & title, const std::string & fallback) {
    std::string out;
    for (const char c : title) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_') {
            out += c;
        } else if ((c == ' ' || c == '.') && !out.empty() && out.back() != '-') {
            out += '-';
        }
        if (out.size() >= 40) {
            break;
        }
    }
    while (!out.empty() && out.back() == '-') {
        out.pop_back();
    }
    return out.empty() ? fallback : out;
}

std::string header_value(const std::map<std::string, std::string> & headers, const std::string & name) {
    for (const auto & [k, v] : headers) {
        if (k.size() == name.size() && std::equal(k.begin(), k.end(), name.begin(), [](char a, char b) {
                return std::tolower((unsigned char) a) == std::tolower((unsigned char) b);
            })) {
            return v;
        }
    }
    return "";
}

json rpc_result(const json & id, const json & result) {
    return { {"jsonrpc", "2.0"}, {"id", id}, {"result", result} };
}

json rpc_error(const json & id, int code, const std::string & message) {
    return { {"jsonrpc", "2.0"}, {"id", id}, {"error", { {"code", code}, {"message", message} }} };
}

json text_content(const std::string & text) {
    return { {"type", "text"}, {"text", text} };
}

json tool_error(const std::string & message) {
    json content = json::array();
    content.push_back(text_content(message));
    return { {"content", content}, {"isError", true} };
}

std::string sse_message(const json & msg) {
    return "event: message\ndata: " + msg.dump() + "\n\n";
}

// the message of an error that server_routes::run_tts returns as the JSON body of the /tts error
std::string error_message(const std::string & err) {
    const json j = json::parse_no_throw(err);
    if (!j.is_discarded() && j.is_object()) {
        const json e = j.contains("error") ? j.at("error") : j;
        if (e.is_object() && e.contains("message") && e.at("message").is_string()) {
            return e.at("message").get<std::string>();
        }
    }
    return err;
}

std::string protocol_version(const json & params) {
    std::string version = k_protocol_versions[0];
    if (params.is_object() && params.contains("protocolVersion") && params.at("protocolVersion").is_string()) {
        const std::string requested = params.at("protocolVersion").get<std::string>();
        for (const char * v : k_protocol_versions) {
            if (requested == v) {
                version = requested;
            }
        }
    }
    return version;
}

json annotations(bool read_only, bool destructive) {
    return { {"readOnlyHint", read_only}, {"destructiveHint", destructive}, {"idempotentHint", read_only}, {"openWorldHint", false} };
}

server_http_res_ptr json_response(int status, const std::string & body) {
    auto res = std::make_unique<server_http_res>();
    res->status       = status;
    res->content_type = "application/json; charset=utf-8";
    res->data         = body;
    res->headers["Access-Control-Expose-Headers"] = "Mcp-Session-Id";
    return res;
}

std::string base_url_of(const server_http_req & req) {
    std::string host  = header_value(req.headers, "Host");
    std::string proto = header_value(req.headers, "X-Forwarded-Proto");
    if (proto.empty()) {
        proto = "http";
    }
    if (host.empty()) {
        host = "localhost";
    }
    return proto + "://" + host;
}

void register_routes(const server_http_context & ctx_http, handler & h) {
    handler * m = &h;

    ctx_http.post("/mcp", [m](const server_http_req & req) -> server_http_res_ptr {
        const json message = json::parse_no_throw(req.body);
        if (message.is_discarded()) {
            return json_response(400, rpc_error(nullptr, k_rpc_parse_error, "parse error").dump());
        }
        const std::string base_url    = base_url_of(req);
        const bool        accepts_sse = header_value(req.headers, "Accept").find("text/event-stream") != std::string::npos;

        // one request; a batch (array) is answered request by request, without streaming
        auto dispatch = [&](const json & msg, bool allow_stream, server_http_res_ptr * stream_res) -> json {
            if (!msg.is_object() || !msg.contains("method") || !msg.at("method").is_string()) {
                return rpc_error(msg.is_object() && msg.contains("id") ? msg.at("id") : json(nullptr), k_rpc_invalid_request, "invalid request");
            }
            const std::string method = msg.at("method").get<std::string>();
            const json        id     = msg.contains("id") ? msg.at("id") : json(nullptr);
            const json        params = msg.contains("params") && msg.at("params").is_object() ? msg.at("params") : json::object();
            if (!msg.contains("id")) {
                return json(nullptr);  // notification: nothing to answer
            }
            if (method == "initialize") {
                return rpc_result(id, m->initialize_result(params));
            }
            if (method == "ping") {
                return rpc_result(id, json::object());
            }
            if (method == "tools/list") {
                return rpc_result(id, m->tools_list());
            }
            if (method == "resources/list") {
                return rpc_result(id, { {"resources", json::array()} });
            }
            if (method == "resources/templates/list") {
                return rpc_result(id, { {"resourceTemplates", json::array()} });
            }
            if (method == "prompts/list") {
                return rpc_result(id, { {"prompts", json::array()} });
            }
            if (method != "tools/call") {
                return rpc_error(id, k_rpc_method_not_found, "method not found: " + method);
            }
            if (!params.contains("name") || !params.at("name").is_string()) {
                return rpc_error(id, k_rpc_invalid_params, "tools/call needs a tool name");
            }
            const std::string name = params.at("name").get<std::string>();
            const json args = params.contains("arguments") && params.at("arguments").is_object() ? params.at("arguments") : json::object();

            tool_call c;
            c.id           = id;
            c.name         = name;
            c.args         = args;
            c.base_url     = base_url;
            c.allow_stream = allow_stream;
            c.should_stop  = req.should_stop;
            if (params.contains("_meta") && params.at("_meta").is_object() && params.at("_meta").contains("progressToken")) {
                c.progress_token = params.at("_meta").at("progressToken");
            }
            server_http_res_ptr stream;
            const json result = m->call(c, stream);
            if (stream && stream_res) {
                *stream_res = std::move(stream);
            }
            return result;
        };

        if (message.is_array()) {
            json responses = json::array();
            for (const auto & item : message) {
                const json r = dispatch(item, false, nullptr);
                if (!r.is_null()) {
                    responses.push_back(r);
                }
            }
            if (responses.empty()) {
                return json_response(202, "");
            }
            return json_response(200, responses.dump());
        }

        server_http_res_ptr stream_res;
        const json r = dispatch(message, accepts_sse, &stream_res);
        if (stream_res) {
            return stream_res;
        }
        if (r.is_null()) {
            return json_response(202, "");
        }
        auto res = json_response(200, r.dump());
        if (message.is_object() && message.contains("method") && message.at("method").is_string() &&
            message.at("method").get<std::string>() == "initialize") {
            std::random_device rd;
            char sid[40];
            snprintf(sid, sizeof(sid), "%08x%08x%08x%08x", rd(), rd(), rd(), rd());
            res->headers["Mcp-Session-Id"] = sid;
        }
        return res;
    });

    // no server-initiated stream: every answer comes on the POST
    ctx_http.get("/mcp", [](const server_http_req &) -> server_http_res_ptr {
        auto res = json_response(405, rpc_error(nullptr, k_rpc_invalid_request, "use POST").dump());
        res->headers["Allow"] = "POST, DELETE";
        return res;
    });

    // the client ends its session; nothing is kept per session
    ctx_http.del("/mcp", [](const server_http_req &) -> server_http_res_ptr {
        return json_response(200, "");
    });
}

} // namespace mcp_http
