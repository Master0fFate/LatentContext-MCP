export async function measure(name: string, runs: number, fn: (i: number) => unknown) {
    const times: number[] = [];
    for (let i = 0; i < runs; i++) {
        const start = performance.now();
        await fn(i);
        times.push(performance.now() - start);
    }
    times.sort((a, b) => a - b);
    console.log(JSON.stringify({ name, runs, meanMs: +(times.reduce((a, b) => a + b) / runs).toFixed(3),
        p95Ms: +times[Math.ceil(runs * 0.95) - 1].toFixed(3) }));
}
