#pragma once

#include "ggml-backend.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

// the parts of a Jeveration text-to-image model around its backbone (see conversion/jeveration.py):
//   random state -> input rows of the backbone, its hidden rows -> image codes, codes + prompt -> picture
// the backbone runs in the llama_context of the server; all calls are made by the thread that owns that context
struct server_image_model {
    // random draw every image starts from
    struct state {
        std::vector<float> rows; // n_code rows of code_dim values
        float t = 0.0f;          // share of the masked rows
    };

    // dev nullptr means CPU; throws std::runtime_error
    server_image_model(const std::string & fname, ggml_backend_dev_t dev, int n_threads);
    ~server_image_model();

    int32_t n_code() const;
    int32_t n_embd() const; // row width of the backbone
    int32_t size()   const; // side of the square picture in pixels
    int32_t n_prompt_max() const; // the prompt is cut to this many tokens
    bool    can_edit() const; // the decoder can read a source picture
    const std::string & prompt_template() const; // user message, with {prompt}

    size_t size_weights() const;
    size_t size_compute() const;

    state draw_state(uint32_t seed) const;

    // the functions below throw std::runtime_error if a graph fails

    // input rows of the backbone, n_code x n_embd
    std::vector<float> embed(const state & st);

    // hidden: the rows of the backbone after its final norm, returns n_code rows of logits over the codebook
    std::vector<float> logits(const state & st, const float * hidden);

    // one code per row, drawn from the softmax of its logits
    std::vector<int32_t> sample(const std::vector<float> & logits, uint32_t seed) const;

    // CLIP token ids of a text, padded to the context of the text tower
    std::vector<int32_t> clip_tokenize(const std::string & text) const;

    // rows the decoder reads the prompt from
    std::vector<float> encode_text(const std::string & text);

    // RGB values in [0, 1], row by row
    std::vector<float> decode(const std::vector<int32_t> & codes, const std::vector<float> & text);

    // same, for an edit: source holds size x size RGB pixels, task is a server_image_task::decoder_id
    std::vector<float> decode(const std::vector<int32_t> & codes, const std::vector<float> & text, const std::vector<uint8_t> & source, int32_t task);

    // move the weights to host memory and free the device, and back (--sleep-mode park)
    bool park();
    bool unpark();

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

// the kinds of edits the model is trained for
struct server_image_task {
    const char * name;
    const char * instruction; // what the backbone reads after the source picture, with {prompt}
    const char * text;        // what the decoder reads, with {prompt}
    int32_t      decoder_id;
    bool         needs_prompt;

    static const std::vector<server_image_task> & all();
    static const server_image_task * find(const std::string & name); // nullptr if unknown
};

// the source picture of an edit as the model reads it: the shorter side scaled to size, the center cut out, and what the
// task needs (grey for "colorize", white lines on black for "edges")
std::vector<uint8_t> server_image_prepare(const uint8_t * rgb, int32_t width, int32_t height, int32_t size, const std::string & task);

// 8-bit RGB PNG of a picture with values in [0, 1]
std::string server_image_to_png(const std::vector<float> & rgb, int32_t width, int32_t height);
