#pragma once

#include "server-common.h"
#include "server-http.h"

#include <functional>
#include <map>
#include <string>

// MCP over streamable HTTP (POST /mcp): the parts shared by the tool servers inside llama-server (songs, pictures)
namespace mcp_http {

inline constexpr int    k_rpc_parse_error      = -32700;
inline constexpr int    k_rpc_invalid_request  = -32600;
inline constexpr int    k_rpc_method_not_found = -32601;
inline constexpr int    k_rpc_invalid_params   = -32602;

// one tools/call request
struct tool_call {
    json        id;
    std::string name;
    json        args;
    json        progress_token = nullptr;
    std::string base_url;             // of this server as the client reached it
    bool        allow_stream = false; // the client accepts text/event-stream
    std::function<bool()> should_stop;
};

struct handler {
    virtual ~handler() = default;

    virtual json initialize_result(const json & params) const = 0;
    virtual json tools_list() const = 0;

    // returns the JSON-RPC response, or null with stream set to a response that streams it
    virtual json call(const tool_call & c, server_http_res_ptr & stream) = 0;
};

// h must outlive the HTTP server
void register_routes(const server_http_context & ctx_http, handler & h);

// the protocol version for the answer to an initialize request
std::string protocol_version(const json & params);

json rpc_result(const json & id, const json & result);
json rpc_error(const json & id, int code, const std::string & message);
json text_content(const std::string & text);
json tool_error(const std::string & message);
json annotations(bool read_only, bool destructive);
std::string sse_message(const json & msg);

// the message of the JSON body of an error response
std::string error_message(const std::string & err);

server_http_res_ptr json_response(int status, const std::string & body);
std::string base_url_of(const server_http_req & req);
std::string header_value(const std::map<std::string, std::string> & headers, const std::string & name);

std::string local_time(const char * fmt);
std::string trim(const std::string & s);
std::string utf8_prefix(const std::string & s, size_t max_bytes); // cut at a character boundary
std::string file_slug(const std::string & title, const std::string & fallback); // for file names

} // namespace mcp_http
