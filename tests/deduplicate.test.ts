import assert from "node:assert/strict";
import { test } from "bun:test";
import { deduplicate } from "../src/deduplicate.js";

test("rare-term probes match a linear first-match scan, including replacements and threshold ties", () => {
    let seed = 41;
    function next() {
        seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
        return seed / 2 ** 32;
    }
    const items = Array.from({ length: 300 }, (_, id) => ({
        id, score: next(), termSet: new Set(Array.from("abcdefghijk").filter(() => next() < 0.4)),
    }));
    items[0].termSet.clear();
    items[1].termSet.clear();
    for (const threshold of [0, 0.1, 0.5, 2 / 3, 0.85, 1]) {
        const expected: typeof items = [];
        for (const item of items) {
            const index = expected.findIndex(other => {
                const overlap = [...item.termSet].filter(term => other.termSet.has(term)).length;
                return threshold === 0 || overlap / (item.termSet.size + other.termSet.size - overlap) >= threshold;
            });
            if (index < 0) expected.push(item);
            else if (item.score > expected[index].score) expected[index] = item;
        }
        const actual = deduplicate(items, threshold, (a, b) => b.score - a.score);
        assert.deepEqual(actual, expected);
    }
});

test("shared vocabulary does not trigger an all-pairs scan on 10k distinct notes", () => {
    const stats = { comparisons: 0 };
    const items = Array.from({ length: 10_000 }, (_, i) => ({
        termSet: new Set(["deployment", "rollback", "release", "task-" + i]),
    }));
    assert.equal(deduplicate(items, 0.85, () => 0, stats).length, items.length);
    assert.equal(stats.comparisons, 0);
});

test("singleton postings still find slot zero and follow replacement terms", () => {
    const notes = [["red", "oak"], ["red", "oak", "leaf"], ["oak", "leaf"], ["red", "birch"]]
        .map((terms, score) => ({termSet: new Set(terms), score}));
    // The second note replaces the first at exactly 2/3 overlap. The next
    // note must see 'leaf' and remove the previous slot's 'red' posting.
    assert.deepEqual(deduplicate(notes, 2/3, (a,b) => b.score-a.score), [notes[2],notes[3]]);
});
