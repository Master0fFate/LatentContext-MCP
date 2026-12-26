// Build-time only. Compile each trusted code-languages.ts query with the same
// pinned Tree-sitter implementation used at runtime. Emit typed C initializers
// for the immutable tables read by its cursor. No process pointers or serialized
// struct layouts are saved. Review these fields on any Tree-sitter upgrade.
#include "lib.c"

#define LANGUAGE(id, fn, query) extern const TSLanguage *fn(void);
#include "languages.h"
#undef LANGUAGE

// Web Tree-sitter evaluates text predicates in its binding. Compile the exact
// singleton comparisons used by the Ruby and Elixir queries. A new predicate
// needs explicit support here, otherwise the build must stop.
static void emit_predicates(const TSQuery *q) {
    if (!q->predicate_steps.size) return;
    printf("static const Predicate rules[%u] = {\n", ts_query_pattern_count(q));
    for (uint32_t i = 0; i < ts_query_pattern_count(q); ++i) {
        uint32_t count, len;
        const TSQueryPredicateStep *steps = ts_query_predicates_for_pattern(q, i, &count);
        if (!count) continue;
        if (count < 4 || count > 34 || steps[0].type != TSQueryPredicateStepTypeString ||
            steps[1].type != TSQueryPredicateStepTypeCapture ||
            steps[count - 1].type != TSQueryPredicateStepTypeDone) goto unsupported;
        const char *op = ts_query_string_value_for_id(q, steps[0].value_id, &len);
        bool negate = !strcmp(op, "not-any-of?");
        if (!negate && strcmp(op, "any-of?") && (strcmp(op, "eq?") || count != 4)) goto unsupported;
        printf("[%u] = {%u,%d,{", i, steps[1].value_id, negate);
        for (uint32_t j = 2; j < count - 1; ++j) {
            if (steps[j].type != TSQueryPredicateStepTypeString) goto unsupported;
            const char *value = ts_query_string_value_for_id(q, steps[j].value_id, &len);
            if (strspn(value, "abcdefghijklmnopqrstuvwxyz_") != len) goto unsupported;
            printf("\"%s\",", value);
        }
        printf("NULL}},\n");
    }
    printf("};\n*predicates = rules;\n");
    return;
unsupported:
    fprintf(stderr, "Unsupported query predicate\n");
    exit(1);
}

static void emit(const char *id, const TSLanguage *lang, const char *function, const char *text) {
    uint32_t offset = 0;
    TSQueryError error = TSQueryErrorNone;
    TSQuery *q = ts_query_new(lang, text, (uint32_t)strlen(text), &offset, &error);
    if (!q) {
        fprintf(stderr, "Cannot precompile %s query (error %d, byte %u)\n", id, error, offset);
        exit(1);
    }
    printf("if (!strcmp(id, \"%s\")) {\n", id);
    emit_predicates(q);
    printf("static QueryStep steps[] = {\n");
    for (uint32_t i = 0; i < q->steps.size; ++i) {
        QueryStep s = q->steps.contents[i];
        printf("{%u,%u,%u,{", s.symbol, s.supertype_symbol, s.field);
        for (int j = 0; j < MAX_STEP_CAPTURE_COUNT; ++j) printf("%u,", s.capture_ids[j]);
        printf("},%u,%u,%u,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d},\n",
               s.depth, s.alternative_index, s.negated_field_list_id, s.is_named, s.is_immediate,
               s.is_last_child, s.is_pass_through, s.is_dead_end, s.alternative_is_immediate,
               s.contains_captures, s.root_pattern_guaranteed, s.parent_pattern_guaranteed, s.is_missing);
    }
    printf("};\nstatic PatternEntry patterns[] = {\n");
    for (uint32_t i = 0; i < q->pattern_map.size; ++i) {
        PatternEntry p = q->pattern_map.contents[i];
        printf("{%u,%u,%d},\n", p.step_index, p.pattern_index, p.is_rooted);
    }
    printf("};\nstatic TSFieldId negated[] = {");
    for (uint32_t i = 0; i < q->negated_fields.size; ++i) printf("%u,", q->negated_fields.contents[i]);
    printf("0};\nstatic TSSymbol repeats[] = {");
    for (uint32_t i = 0; i < q->repeat_symbols_with_rootless_patterns.size; ++i) {
        printf("%u,", q->repeat_symbols_with_rootless_patterns.contents[i]);
    }
    printf("0};\nstatic const char captures[] = {");
    for (uint32_t i = 0; i < ts_query_capture_count(q); ++i) {
        uint32_t length;
        const char *name = ts_query_capture_name_for_id(q, i, &length);
        for (uint32_t j = 0; j < length; ++j) printf("%d,", name[j]);
        printf("0,");
    }
    printf("0};\nif (capacity < sizeof(captures)) return false;\n");
    printf("memcpy(names, captures, sizeof(captures));\n");
    printf("*query = (TSQuery){.language=%s(), .wildcard_root_pattern_count=%u,\n",
           function, q->wildcard_root_pattern_count);
    printf(".steps={steps,%u,%u},\n", q->steps.size, q->steps.size);
    printf(".pattern_map={patterns,%u,%u},\n", q->pattern_map.size, q->pattern_map.size);
    printf(".negated_fields={negated,%u,%u},\n", q->negated_fields.size, q->negated_fields.size);
    uint32_t count = q->repeat_symbols_with_rootless_patterns.size;
    printf(".repeat_symbols_with_rootless_patterns={repeats,%u,%u}};\nreturn true;\n}\n", count, count);
    ts_query_delete(q);
}

int main(void) {
#define LANGUAGE(id, fn, query) emit(#id, fn(), #fn, query);
#include "languages.h"
#undef LANGUAGE
    return 0;
}
