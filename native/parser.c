#include "lib.c"
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

#define LANGUAGE(id, fn, query) extern const TSLanguage *fn(void);
#include "languages.h"
#undef LANGUAGE

typedef struct {
    uint32_t capture;
    bool negate;
    const char *values[32];
} Predicate;

static bool init_query(const char *id, TSQuery *query, const Predicate **predicates, char *names, uint32_t capacity) {
#include "queries.h"
    return false;
}

// Each handle belongs to one worker and one batch. Only scalar positions cross
// the ABI. Source and output buffers are borrowed for the duration of a call.
typedef struct {
    TSParser *parser;
    TSQuery query;
    const Predicate *predicates;
    TSQueryCursor *cursor;
} Indexer;

EXPORT void lc_close(Indexer *ctx) {
    if (!ctx) return;
    if (ctx->cursor) ts_query_cursor_delete(ctx->cursor);
    if (ctx->parser) ts_parser_delete(ctx->parser);
    free(ctx);
}

EXPORT Indexer *lc_open(const char *id, char *names, uint32_t capacity) {
    Indexer *ctx = calloc(1, sizeof(Indexer));
    if (!ctx) return NULL;
    if (!init_query(id, &ctx->query, &ctx->predicates, names, capacity)) goto fail;
    ctx->parser = ts_parser_new();
    if (!ctx->parser || !ts_parser_set_language(ctx->parser, ctx->query.language)) goto fail;
    ctx->cursor = ts_query_cursor_new();
    if (!ctx->cursor) goto fail;
    return ctx;
fail:
    lc_close(ctx);
    return NULL;
}

typedef struct {
    const char *text;
    uint32_t size;
} Input;

static const char *read_text(void *payload, uint32_t offset, TSPoint point, uint32_t *size) {
    (void)point;
    const Input *input = payload;
    *size = offset < input->size ? input->size - offset : 0;
    return *size ? input->text + offset : NULL;
}

static bool reject_invalid(TSParseState *state) {
    return state->has_error;
}

// The only literal tests in the bundled queries compare ASCII keywords.
static bool accepts(const Predicate *rule, TSQueryMatch match, const char *text) {
    if (!rule->values[0]) return true;
    for (uint32_t i = 0; i < match.capture_count; ++i) {
        TSQueryCapture capture = match.captures[i];
        if (capture.index != rule->capture) continue;
        uint32_t start = ts_node_start_byte(capture.node);
        uint32_t n = ts_node_end_byte(capture.node) - start;
        for (const char *const *value = rule->values; *value; ++value) {
            if ((strlen(*value) * 2) != n) continue;
            uint32_t j = 0;
            while (j < n && text[start + j] == (*value)[j / 2] && !text[start + j + 1]) j += 2;
            if (j == n) return !rule->negate;
        }
        return rule->negate;
    }
    return false;
}

// Result format: validity, then five words per capture (see code-native.ts).
// Return required capacity in words. Never write past the caller's buffer.
EXPORT uint32_t lc_parse(Indexer *ctx, const char *text, uint32_t bytes, uint32_t partial,
                         uint32_t *out, uint32_t capacity) {
    if (!ctx || !text || !out || !capacity) return 0;
    Input source = {text, bytes};
    TSInput input = {&source, read_text, TSInputEncodingUTF16LE, NULL};
    TSParseOptions options = {NULL, partial ? NULL : reject_invalid};
    TSTree *tree = ts_parser_parse_with_options(ctx->parser, NULL, input, options);
    if (!tree) {
        ts_parser_reset(ctx->parser);
        out[0] = 0;
        return partial ? 0 : 1;
    }
    TSNode root = ts_tree_root_node(tree);
    out[0] = !ts_node_has_error(root);
    uint32_t used = 1;
    if (partial || out[0]) {
        ts_query_cursor_exec(ctx->cursor, &ctx->query, root);
        TSQueryMatch match;
        while (ts_query_cursor_next_match(ctx->cursor, &match)) {
            if (ctx->predicates && !accepts(&ctx->predicates[match.pattern_index], match, text)) continue;
            for (uint32_t i = 0; i < match.capture_count; ++i) {
                if (used > UINT32_MAX - 5) {
                    ts_tree_delete(tree);
                    return 0;
                }
                if (used + 5 <= capacity) {
                    TSQueryCapture capture = match.captures[i];
                    TSNode node = capture.node;
                    TSPoint start = ts_node_start_point(node);
                    TSPoint end = ts_node_end_point(node);
                    out[used] = (capture.index << 1) | (i + 1 == match.capture_count);
                    out[used + 1] = ts_node_start_byte(node) / 2;
                    out[used + 2] = ts_node_end_byte(node) / 2;
                    out[used + 3] = start.row;
                    out[used + 4] = end.row - (end.column == 0 && end.row > start.row);
                }
                used += 5;
            }
        }
        if (ts_query_cursor_did_exceed_match_limit(ctx->cursor)) used = 0;
    }
    ts_tree_delete(tree);
    return used;
}
