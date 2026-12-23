#pragma once

#include "server-http.h"

#include <memory>

struct common_params;
struct server_routes;

// MCP server endpoint for pictures (--enable-mcp-images): POST /mcp speaks MCP over streamable HTTP and offers
// generate_image, edit_image, get_image, list_images and delete_images, so that a chat model can use the image model of
// this server as a tool. GET /mcp/images/<id>.png serves the pictures.
struct server_mcp_image {
    server_mcp_image(const common_params & params, server_routes & routes);
    ~server_mcp_image();

    void register_routes(const server_http_context & ctx_http);

    struct impl;
private:
    std::unique_ptr<impl> pimpl;
};
