#include "server-mcp-image.h"

#include "server-mcp-http.h"
#include "server-common.h"
#include "server-context.h"
#include "server-image.h"

#include "base64.hpp"
#include "build-info.h"
#include "common.h"
#include "log.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <random>
#include <sstream>

namespace fs = std::filesystem;

using namespace mcp_http;

// pictures whose PNG stays in memory; older ones keep only their file (or are forgotten when there is none)
static constexpr size_t k_images_in_memory = 64;
static constexpr int    k_images_per_call  = 4;
static constexpr int    k_list_default     = 20;
static constexpr int    k_list_max         = 200;

struct mcp_image {
    std::string id;
    std::string task;   // "generate" or the kind of the edit
    std::string prompt;
    std::string source; // id of the edited picture, if this server made it
    std::string file;
    std::string created;
    int64_t     seed = 0;
    std::shared_ptr<const std::string> png; // null once dropped from memory, then read back from file
};

using mcp_image_ptr = std::shared_ptr<mcp_image>;

struct server_mcp_image::impl : mcp_http::handler {
    server_routes & routes;
    fs::path        dir;
    std::string     instance; // 4 hex digits, so ids of one run do not repeat those of another

    std::mutex                 mtx;
    std::vector<mcp_image_ptr> images; // oldest first
    uint64_t                   n_images = 0;

    impl(const common_params & params, server_routes & routes) : routes(routes) {
        char buf[8];
        snprintf(buf, sizeof(buf), "%04x", (unsigned) (std::random_device{}() & 0xffff));
        instance = buf;
        if (!params.mcp_images_dir.empty()) {
            dir = fs::u8path(params.mcp_images_dir);
            std::error_code ec;
            fs::create_directories(dir, ec);
            if (ec) {
                SRV_WRN("MCP images: cannot create %s (%s), pictures stay in memory\n", params.mcp_images_dir.c_str(), ec.message().c_str());
                dir.clear();
            }
        }
    }

    mcp_image_ptr store(mcp_image && data) {
        auto img = std::make_shared<mcp_image>(std::move(data));
        img->created = local_time("%Y-%m-%d %H:%M:%S");

        std::lock_guard<std::mutex> lk(mtx);
        img->id = "img-" + instance + "-" + std::to_string(++n_images);
        if (!dir.empty()) {
            const std::string name = img->prompt.empty() ? img->task : img->prompt;
            const fs::path path = dir / fs::u8path(local_time("%Y%m%d-%H%M%S") + "_" + img->id + "_" + file_slug(name, "picture") + ".png");
            std::ofstream f(path, std::ios::binary);
            if (f && f.write(img->png->data(), (std::streamsize) img->png->size())) {
                img->file = path.u8string();
            } else {
                SRV_WRN("MCP images: failed to write %s\n", path.u8string().c_str());
            }
        }
        images.push_back(img);

        size_t in_memory = 0;
        for (auto it = images.rbegin(); it != images.rend(); ++it) {
            if ((*it)->png && ++in_memory > k_images_in_memory) {
                (*it)->png.reset();
            }
        }
        images.erase(std::remove_if(images.begin(), images.end(), [](const mcp_image_ptr & x) { return !x->png && x->file.empty(); }),
                     images.end());
        return img;
    }

    // the PNG of a picture, read back from its file when it left memory
    std::shared_ptr<const std::string> load_png(const mcp_image_ptr & img) {
        std::string file;
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (img->png) {
                return img->png;
            }
            file = img->file;
        }
        std::ifstream f(fs::u8path(file), std::ios::binary);
        if (!f) {
            return nullptr;
        }
        std::ostringstream ss;
        ss << f.rdbuf();
        return std::make_shared<const std::string>(ss.str());
    }

    // "latest", an id, an id with .png, or a url that ends in one
    mcp_image_ptr find(std::string ref) {
        ref = trim(ref);
        std::lock_guard<std::mutex> lk(mtx);
        if (ref == "latest" || ref == "last" || ref == "newest") {
            return images.empty() ? nullptr : images.back();
        }
        ref = ref.substr(0, ref.find_first_of("?#"));
        const size_t slash = ref.find_last_of('/');
        if (slash != std::string::npos) {
            ref = ref.substr(slash + 1);
        }
        if (string_ends_with(ref, ".png")) {
            ref.resize(ref.size() - 4);
        }
        for (const auto & img : images) {
            if (img->id == ref) {
                return img;
            }
        }
        return nullptr;
    }

    static std::string url(const mcp_image & img, const std::string & base_url) {
        return base_url + "/mcp/images/" + img.id + ".png";
    }

    static json describe(const mcp_image & img, const std::string & base_url) {
        json out = {
            {"id",      img.id},
            {"url",     url(img, base_url)},
            {"task",    img.task},
            {"prompt",  img.prompt},
            {"seed",    img.seed},
            {"created", img.created},
        };
        if (!img.source.empty()) {
            out["source"] = img.source;
        }
        if (!img.file.empty()) {
            out["file"] = img.file;
        }
        return out;
    }

    // the descriptions, and the pictures as MCP image content
    json images_result(const std::vector<mcp_image_ptr> & list, const std::string & base_url, bool with_images, const std::string & note) {
        json out = { {"images", json::array()} };
        json pictures = json::array();
        for (const auto & img : list) {
            json desc = describe(*img, base_url);
            if (with_images) {
                const auto png = load_png(img);
                if (png) {
                    pictures.push_back({ {"type", "image"}, {"data", base64::encode(png->data(), png->size())}, {"mimeType", "image/png"} });
                } else {
                    desc["error"] = "the file of this picture is gone";
                }
            }
            out["images"].push_back(std::move(desc));
        }
        if (!note.empty()) {
            out["message"] = note;
        }
        json content = json::array({ text_content(out.dump(2)) });
        for (auto & picture : pictures) {
            content.push_back(std::move(picture));
        }
        return { {"content", content} };
    }

    //
    // MCP
    //

    json initialize_result(const json & params) const override {
        const json info = routes.images_info();
        const bool can_edit = json_value(info, "can_edit", false);
        std::string instructions =
            "This server makes pictures locally with an image model (" + json_value(info, "model", std::string("an image model")) + "), "
            "in less than a second each. Call generate_image with a full description of the picture.";
        if (can_edit) {
            instructions += " Call edit_image to restyle or colorize a picture, or to turn a drawing into a picture.";
        }
        instructions += " The tools return the pictures, their ids and urls: the chat shows the pictures, also give the user the url. "
            "list_images shows the pictures made since the server started, get_image returns one again, delete_images removes them.";
        if (!dir.empty()) {
            instructions += " Pictures are saved as PNG files in " + dir.u8string() + "; delete_images also deletes the files.";
        } else {
            instructions += " Pictures stay in memory only, until the server stops or delete_images removes them.";
        }
        return {
            {"protocolVersion", protocol_version(params)},
            {"capabilities",    { {"tools", { {"listChanged", false} }} }},
            {"serverInfo",      { {"name", "llama-server-images"}, {"title", "llama.cpp image server"}, {"version", std::string(llama_build_info())} }},
            {"instructions",    instructions},
        };
    }

    json tools_list() const override {
        const json info = routes.images_info();
        const std::string size = json_value(info, "size", std::string("512x512"));

        const json n_schema = {
            {"type", "integer"}, {"minimum", 1}, {"maximum", k_images_per_call}, {"default", 1},
            {"description", "Number of variants to make."},
        };
        const json seed_schema = {
            {"type", "integer"}, {"minimum", 0},
            {"description", "Random seed; the same seed and arguments give the same picture. Omit for a new one."},
        };
        const json return_schema = {
            {"type", "boolean"}, {"default", true},
            {"description", "true returns the picture so the chat can show it; false returns only the description and url."},
        };

        json tools = json::array();
        tools.push_back({
            {"name",        "generate_image"},
            {"title",       "Generate image"},
            {"description", "Make a picture from a description. Returns a " + size + " PNG with its id, url and seed in less than a second."},
            {"inputSchema", { {"type", "object"},
                              {"properties", {
                                  {"prompt", { {"type", "string"},
                                               {"description", "The picture in full English sentences: the subject, what it does, the surroundings, light, "
                                                               "colors and style (photo, oil painting, 3D render, ...). Translate requests in other languages. "
                                                               "At most about 100 words are used. Readable text in the picture does not work."} }},
                                  {"n",            n_schema},
                                  {"seed",         seed_schema},
                                  {"return_image", return_schema},
                              }},
                              {"required", json::array({"prompt"})} }},
            {"annotations", annotations(false, false)},
        });
        if (json_value(info, "can_edit", false)) {
            tools.push_back({
                {"name",        "edit_image"},
                {"title",       "Edit image"},
                {"description", "Make a new picture from an existing one: restyle a photo, colorize a black-and-white photo, or turn a line drawing or depth "
                                "map into a picture. The source is cut to a square, the result is a " + size + " PNG. It repaints the whole picture and "
                                "cannot reliably add, remove or replace single things."},
                {"inputSchema", { {"type", "object"},
                                  {"properties", {
                                      {"image", { {"type", "string"},
                                                  {"description", "The picture to edit: the id of a picture this server made (e.g. \"img-1a2b-3\"), \"latest\" for "
                                                                  "the newest one, an http(s) url or a data URL."} }},
                                      {"task",  { {"type", "string"}, {"enum", info.at("tasks")},
                                                  {"description", "anime, ghibli, watercolor: restyle a photo, no prompt needed. colorize: add colors to a "
                                                                  "black-and-white photo, no prompt needed. edges: the image is a line drawing or edge map, prompt "
                                                                  "describes the picture to make from it. depth: the image is a depth map (bright is near), prompt "
                                                                  "describes the picture. free: any other change of the look, experimental, prompt is the "
                                                                  "instruction, e.g. \"Turn this image into pixel art.\""} }},
                                      {"prompt", { {"type", "string"},
                                                   {"description", "Needed for edges, depth and free, in English; ignored by the other tasks."} }},
                                      {"n",            n_schema},
                                      {"seed",         seed_schema},
                                      {"return_image", return_schema},
                                  }},
                                  {"required", json::array({"image", "task"})} }},
                {"annotations", annotations(false, false)},
            });
        }
        tools.push_back({
            {"name",        "get_image"},
            {"title",       "Get image"},
            {"description", "Return a picture made earlier, with its prompt, seed and url."},
            {"inputSchema", { {"type", "object"},
                              {"properties", {
                                  {"id",           { {"type", "string"}, {"description", "Picture id (e.g. \"img-1a2b-3\"), its url, or \"latest\" for the newest."} }},
                                  {"return_image", return_schema},
                              }},
                              {"required", json::array({"id"})} }},
            {"annotations", annotations(true, false)},
        });
        tools.push_back({
            {"name",        "list_images"},
            {"title",       "List images"},
            {"description", "List the pictures this server made since it started, newest first, with id, prompt, seed, url and file."},
            {"inputSchema", { {"type", "object"},
                              {"properties", {
                                  {"limit", { {"type", "integer"}, {"minimum", 1}, {"maximum", k_list_max}, {"default", k_list_default},
                                              {"description", "Maximum number of pictures to list."} }},
                              }} }},
            {"annotations", annotations(true, false)},
        });
        tools.push_back({
            {"name",        "delete_images"},
            {"title",       "Delete images"},
            {"description", std::string("Delete pictures: their ids and urls stop working") + (dir.empty() ? "." : " and their PNG files are deleted from disk.") +
                            " Only delete when the user asks."},
            {"inputSchema", { {"type", "object"},
                              {"properties", {
                                  {"ids", { {"type", "array"}, {"items", { {"type", "string"} }},
                                            {"description", "Ids or urls of the pictures to delete; \"latest\" is the newest one."} }},
                                  {"all", { {"type", "boolean"}, {"default", false}, {"description", "true deletes every picture this server holds."} }},
                              }} }},
            {"annotations", annotations(false, true)},
        });
        return { {"tools", tools} };
    }

    json make_images(const json & args, bool is_edit, const tool_call & c) {
        mcp_image base;
        base.task   = is_edit ? json_value(args, "task", std::string("free")) : "generate";
        base.prompt = trim(json_value(args, "prompt", std::string()));

        json body = { {"prompt", base.prompt}, {"n", std::max(1, std::min(k_images_per_call, json_value(args, "n", 1)))} };
        if (args.contains("seed") && args.at("seed").is_number()) {
            body["seed"] = std::max<int64_t>(0, args.at("seed").get<int64_t>());
        }
        if (is_edit) {
            const std::string ref = trim(json_value(args, "image", std::string()));
            if (ref.empty()) {
                return tool_error("image is required: the id of a picture made here, \"latest\", a url or a data URL");
            }
            if (string_starts_with(ref, "attachment://")) {
                return tool_error("the chat client did not send the picture behind " + ref + ", this server only got the handle");
            }
            const bool is_data = string_starts_with(ref, "data:") || ref.size() > 512;
            const mcp_image_ptr source = is_data ? nullptr : find(ref);
            if (source) {
                const auto png = load_png(source);
                if (!png) {
                    return tool_error("the file of " + source->id + " is gone");
                }
                base.source   = source->id;
                body["image"] = "data:image/png;base64," + base64::encode(png->data(), png->size());
            } else if (is_data || string_starts_with(ref, "http://") || string_starts_with(ref, "https://")) {
                body["image"] = ref;
            } else {
                return tool_error("no picture \"" + ref + "\" (list_images shows the ids)");
            }
            body["task"] = base.task;
        }

        json result;
        std::string error;
        if (!routes.run_images(body, is_edit, c.should_stop, result, error)) {
            return tool_error(std::string(is_edit ? "editing" : "making") + " the picture failed: " + error_message(error));
        }
        std::vector<mcp_image_ptr> list;
        for (const auto & item : result.at("data")) {
            mcp_image img = base;
            img.seed = item.at("seed").get<int64_t>();
            img.png  = std::make_shared<const std::string>(base64::decode(item.at("b64_json").get<std::string>()));
            list.push_back(store(std::move(img)));
            SRV_INF("MCP images: %s, %s, seed %lld\n", list.back()->id.c_str(), list.back()->task.c_str(), (long long) list.back()->seed);
        }
        return images_result(list, c.base_url, json_value(args, "return_image", true), "Done. Give the user the url.");
    }

    json delete_images(const json & args) {
        std::vector<mcp_image_ptr> victims;
        json not_found = json::array();
        if (json_value(args, "all", false)) {
            std::lock_guard<std::mutex> lk(mtx);
            victims = images;
        } else {
            const json ids = args.contains("ids") ? args.at("ids") : json::array();
            for (const auto & v : ids.is_array() ? ids : json::array({ ids })) {
                const mcp_image_ptr img = v.is_string() ? find(v.get<std::string>()) : nullptr;
                if (img) {
                    victims.push_back(img);
                } else {
                    not_found.push_back(v);
                }
            }
            if (victims.empty() && not_found.empty()) {
                return tool_error("name the pictures to delete (ids: [...]) or pass all: true");
            }
        }
        json deleted = json::array();
        json files   = json::array();
        std::lock_guard<std::mutex> lk(mtx);
        for (const auto & img : victims) {
            const auto it = std::find(images.begin(), images.end(), img);
            if (it == images.end()) {
                continue; // named twice
            }
            std::error_code ec;
            if (!img->file.empty() && fs::remove(fs::u8path(img->file), ec)) {
                files.push_back(img->file);
            } else if (ec) {
                SRV_WRN("MCP images: cannot delete %s: %s\n", img->file.c_str(), ec.message().c_str());
            }
            deleted.push_back(img->id);
            images.erase(it);
        }
        const json out = { {"deleted", deleted}, {"files_deleted", files}, {"not_found", not_found} };
        return { {"content", json::array({ text_content(out.dump(2)) })} };
    }

    json list_images(size_t limit, const std::string & base_url) {
        std::lock_guard<std::mutex> lk(mtx);
        json list = json::array();
        for (auto it = images.rbegin(); it != images.rend() && list.size() < limit; ++it) {
            list.push_back(describe(**it, base_url));
        }
        return { {"images", list}, {"total", (int64_t) images.size()} };
    }

    json call(const tool_call & c, server_http_res_ptr &) override {
        if (c.name == "generate_image" || c.name == "edit_image") {
            return rpc_result(c.id, make_images(c.args, c.name == "edit_image", c));
        }
        if (c.name == "get_image") {
            const std::string ref = json_value(c.args, "id", std::string("latest"));
            const mcp_image_ptr img = find(ref);
            if (!img) {
                return rpc_result(c.id, tool_error("no picture \"" + ref + "\" (list_images shows the ids)"));
            }
            return rpc_result(c.id, images_result({ img }, c.base_url, json_value(c.args, "return_image", true), ""));
        }
        if (c.name == "list_images") {
            const int limit = std::max(1, std::min(k_list_max, json_value(c.args, "limit", k_list_default)));
            return rpc_result(c.id, { {"content", json::array({ text_content(list_images(limit, c.base_url).dump(2)) })} });
        }
        if (c.name == "delete_images") {
            return rpc_result(c.id, delete_images(c.args));
        }
        return rpc_error(c.id, k_rpc_invalid_params, "unknown tool: " + c.name);
    }
};

server_mcp_image::server_mcp_image(const common_params & params, server_routes & routes)
    : pimpl(std::make_unique<impl>(params, routes)) {}

server_mcp_image::~server_mcp_image() = default;

void server_mcp_image::register_routes(const server_http_context & ctx_http) {
    impl * m = pimpl.get();
    mcp_http::register_routes(ctx_http, *m);

    ctx_http.get("/mcp/images/:file", [m](const server_http_req & req) -> server_http_res_ptr {
        const mcp_image_ptr img = m->find(req.get_param("file"));
        const auto png = img ? m->load_png(img) : nullptr;
        if (!png) {
            return json_response(404, json({ {"error", { {"code", 404}, {"message", "picture not found"}, {"type", "not_found_error"} }} }).dump());
        }
        auto res = std::make_unique<server_http_res>();
        res->status       = 200;
        res->content_type = "image/png";
        res->data         = *png;
        res->headers["Content-Disposition"] = "inline; filename=\"" + img->id + ".png\"";
        res->headers["Cache-Control"]       = "private, max-age=86400";
        return res;
    });

    ctx_http.get("/mcp/images", [m](const server_http_req & req) -> server_http_res_ptr {
        return json_response(200, m->list_images(k_list_max, base_url_of(req)).dump());
    });

    SRV_INF("MCP image endpoint at /mcp (pictures at /mcp/images)%s%s\n", m->dir.empty() ? "" : ", saving to ",
            m->dir.empty() ? "" : m->dir.u8string().c_str());
}
