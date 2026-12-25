/**
 * Exact Jaccard deduplication. Keep the earliest matching slot and replace its
 * contents only when the new item ranks higher, as in the original linear scan.
 */
export function deduplicate<T extends { termSet: ReadonlySet<string> }>(
    candidates: T[], threshold: number, compare: (a: T, b: T) => number,
    stats?: { comparisons: number }
): T[] {
    const result: T[] = [];
    const postings = new Map<string, Set<number>>();
    for (const candidate of candidates) {
        const terms = candidate.termSet;
        let match = result.length;
        if (threshold <= 0) {
            match = 0;
        } else {
            // If no probe term matches, even a perfect subset of the remaining
            // terms scores below threshold. Probe rare terms first to skip
            // common vocabulary. Use the same division as the final check to
            // avoid rounding away a match exactly on the threshold.
            const ordered = [...terms].sort((a, b) =>
                (postings.get(a)?.size ?? 0) - (postings.get(b)?.size ?? 0));
            const seen = new Set<number>();
            for (let i = 0; i < ordered.length && (ordered.length - i) / terms.size >= threshold; i++) {
                const slots = postings.get(ordered[i]);
                if (!slots) continue;
                for (const slot of slots) {
                    if (slot >= match || seen.has(slot)) continue;
                    seen.add(slot);
                    const other = result[slot].termSet;
                    if (Math.min(terms.size, other.size) / Math.max(terms.size, other.size) < threshold) continue;
                    if (stats) stats.comparisons++;
                    let overlap = 0;
                    for (const term of terms) if (other.has(term)) overlap++;
                    if (overlap / (terms.size + other.size - overlap) >= threshold) match = slot;
                }
            }
        }
        if (match < result.length) {
            if (compare(candidate, result[match]) >= 0) continue;
            for (const term of result[match].termSet) {
                const slots = postings.get(term)!;
                slots.delete(match);
                if (!slots.size) postings.delete(term);
            }
        }
        result[match] = candidate;
        for (const term of terms) {
            let slots = postings.get(term);
            if (!slots) postings.set(term, slots = new Set());
            slots.add(match);
        }
    }
    return result;
}
