#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// Bounded-memory allocator for PNG + JPEG decoding via stb_image.h.
// Prevents decompression bombs from exhausting host RAM on DGX Spark / macOS.
static _Thread_local size_t g_budget = 0;

static void *bounded_malloc(size_t size) {
    if (size > g_budget) return NULL;
    g_budget -= size;
    return malloc(size);
}

static void *bounded_realloc_sized(void *ptr, size_t oldsz, size_t newsz) {
    if (!ptr) return bounded_malloc(newsz);
    if (newsz == 0) {
        free(ptr);
        return NULL;
    }
    if (newsz > oldsz) {
        size_t delta = newsz - oldsz;
        if (delta > g_budget) return NULL;
        g_budget -= delta;
    }
    return realloc(ptr, newsz);
}

static void bounded_free(void *ptr) {
    free(ptr);
}

#define STBI_MALLOC(sz)                  bounded_malloc(sz)
#define STBI_REALLOC_SIZED(p, old, nw)   bounded_realloc_sized((p), (old), (nw))
#define STBI_FREE(p)                     bounded_free(p)
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_NO_SIMD
#define STBI_NO_STDIO
#define STBI_NO_HDR
#define STBI_NO_LINEAR
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include "vendor/stb_image.h"

int ds41_img_info(const unsigned char *data, int len, int *w, int *h, size_t budget) {
    if (!data || len <= 0 || !w || !h) return 0;
    g_budget = budget;
    int comp = 0;
    return stbi_info_from_memory(data, len, w, h, &comp);
}

int ds41_img_decode_rgb(
    const unsigned char *data,
    int len,
    unsigned char *dst_rgb,
    int expected_w,
    int expected_h,
    size_t budget
) {
    if (!data || len <= 0 || !dst_rgb || expected_w <= 0 || expected_h <= 0) return 0;
    g_budget = budget;
    int w = 0, h = 0, comp = 0;
    unsigned char *pixels = stbi_load_from_memory(data, len, &w, &h, &comp, 3);
    if (!pixels) return 0;
    if (w != expected_w || h != expected_h) {
        stbi_image_free(pixels);
        return 0;
    }
    const size_t nbytes = (size_t)w * (size_t)h * 3u;
    memcpy(dst_rgb, pixels, nbytes);
    stbi_image_free(pixels);
    return 1;
}

// ============================================================================
// WebP decoding via the vendored single-file libwebp decoder (vendor/webpdec.h).
//
// vendor/webpdec.h is libwebp 1.6.0's decode + demux path amalgamated into one
// portable C99 header with all SIMD, threads and host file I/O disabled (see
// CREDITS.md for provenance and the pinned upstream commit). The same
// bounded-memory discipline as the stb_image path above applies: libwebp
// exposes no allocator hooks, so for this single translation unit malloc/calloc
// are interposed with budget-checked wrappers. The wrappers are defined before
// the interposition macros and call the real libc functions; every libwebp
// allocation routes through WebPSafeMalloc or WebPSafeCalloc, which call plain
// malloc/calloc. Threads are disabled in the amalgamation, so all allocations
// happen on the calling thread and the existing _Thread_local budget is safe.
// A rejected allocation returns NULL and libwebp fails the decode cleanly.
//
// Still and animated files take one path: the WebPAnimDecoder composites frame
// 1 onto the canvas, which is the first frame Pillow's WebP plugin hands to the
// preprocessing pipeline. The alpha channel is dropped, matching convert('RGB')
// in the reference preprocessing.
#include <math.h>
#include <assert.h>
#include <limits.h>

static void *bounded_webp_malloc(size_t size) {
    if (size > g_budget) return NULL;
    g_budget -= size;
    return malloc(size ? size : 1);
}

static void *bounded_webp_calloc(size_t n, size_t sz) {
    if (n != 0 && sz > SIZE_MAX / n) return NULL;
    const size_t total = n * sz;
    if (total > g_budget) return NULL;
    g_budget -= total;
    return calloc(n ? n : 1, sz ? sz : 1);
}

#define malloc(sz) bounded_webp_malloc(sz)
#define calloc(n, sz) bounded_webp_calloc(n, sz)
#define WEBPDEC_IMPLEMENTATION
#include "vendor/webpdec.h"
#undef malloc
#undef calloc

int ds41_webp_info(const unsigned char *data, int len, int *w, int *h, size_t budget) {
    if (!data || len <= 0 || !w || !h) return 0;
    g_budget = budget;
    return WebPGetInfo(data, (size_t)len, w, h) ? 1 : 0;
}

int ds41_webp_decode_rgb(
    const unsigned char *data,
    int len,
    unsigned char *dst_rgb,
    int expected_w,
    int expected_h,
    size_t budget
) {
    if (!data || len <= 0 || !dst_rgb || expected_w <= 0 || expected_h <= 0) return 0;
    g_budget = budget;

    WebPData webp_data;
    webp_data.bytes = data;
    webp_data.size = (size_t)len;

    WebPAnimDecoderOptions opts;
    WebPAnimDecoderOptionsInit(&opts);
    opts.color_mode = MODE_RGBA;

    WebPAnimDecoder *dec = WebPAnimDecoderNew(&webp_data, &opts);
    if (!dec) return 0;

    int ok = 0;
    WebPAnimInfo info;
    if (WebPAnimDecoderGetInfo(dec, &info) &&
        (int)info.canvas_width == expected_w &&
        (int)info.canvas_height == expected_h &&
        WebPAnimDecoderHasMoreFrames(dec)) {
        uint8_t *frame = NULL;
        int timestamp_ms = 0;
        if (WebPAnimDecoderGetNext(dec, &frame, &timestamp_ms) && frame != NULL) {
            const size_t npix = (size_t)expected_w * (size_t)expected_h;
            for (size_t i = 0; i < npix; i++) {
                dst_rgb[i * 3 + 0] = frame[i * 4 + 0];
                dst_rgb[i * 3 + 1] = frame[i * 4 + 1];
                dst_rgb[i * 3 + 2] = frame[i * 4 + 2];
            }
            ok = 1;
        }
    }
    WebPAnimDecoderDelete(dec);
    return ok;
}
