const chapters = [
  {
    "at": 0.0,
    "read": 3.75,
    "label": "LatentContext",
    "text": "Trace a call through Prettier, then compare startup time, token use and task results."
  },
  {
    "at": 5.75,
    "read": 9.3333,
    "label": "Find a definition",
    "text": "In Prettier, code_explore finds formatWithCursor in src/main/core.js at lines 314–356. The highlighted five lines are the beginning of the actual implementation."
  },
  {
    "at": 11.4667,
    "read": 15.0333,
    "label": "Trace calls",
    "text": "formatDoc calls formatWithCursor at line 384. The implementation calls formatRange at line 334. Both call sites are in src/main/core.js."
  },
  {
    "at": 17.1833,
    "read": 19.6833,
    "label": "Build the index",
    "text": "Prettier’s saved graph has 5,724 files and 10,003 symbols. Each dot in the projection stands for one symbol."
  },
  {
    "at": 22.9,
    "read": 25.75,
    "label": "Reuse on restart",
    "text": "LatentContext reparsed zero files across 144 v4.2.5 restarts of unchanged projects. The source and caller answers matched the first process."
  },
  {
    "at": 28.6167,
    "read": 31.8333,
    "label": "Cached benchmarks",
    "text": "For date-fns, es-toolkit, Prettier and Django on Linux, macOS and Windows, median launch time to a complete source reply fell 32.6–63.0% against v4.2.4. All 144 matched rounds were faster."
  },
  {
    "at": 34.3333,
    "read": 37.1833,
    "label": "Cold benchmarks",
    "text": "Across the same 12 repository and OS pairs, median time to the first lookup fell 6.7–30.5%. Time to the first full graph and source reply fell 1.8–32.9%. Dots are percentages on a common linear scale."
  },
  {
    "at": 40.0333,
    "read": 42.5333,
    "label": "Agent tokens",
    "text": "Three models each attempted four seeded two-file repairs on Linux. Latent Context used 4,728 total tokens and ripgrep used 6,080. Both passed 6 of 12. Code Index MCP passed 7 on 7,590 tokens. ast-grep MCP passed 6 on 5,826 tokens."
  },
  {
    "at": 45.75,
    "read": 48.25,
    "label": "Agent time",
    "text": "Latent Context took 75.08 seconds in total, 15.7% less time than ripgrep at 89.07 seconds. Code Index MCP took 124.06 seconds and ast-grep MCP took 93.76 seconds. These small, constrained tests include failures and retries."
  },
  {
    "at": 51.4667,
    "read": 54.6833,
    "label": "Install",
    "text": "Download the standalone executable for Linux x64 with glibc, Apple Silicon macOS, or Windows x64. Extract it and give the MCP host the absolute executable path."
  },
  {
    "at": 57.1833,
    "read": 60.75,
    "label": "Project",
    "text": "LatentContext supports code search, persistent memory and code review. See github.com/Master0fFate/LatentContext-MCP."
  }
];
// Levels from the final audio mix, sampled five times per second.
const waveform = [33, 17, 15, 35, 43, 30, 31, 18, 16, 34, 32, 53, 36, 23, 37, 38, 31, 30, 59, 42, 39, 33, 40, 49, 45, 63, 62, 53, 88, 83, 79, 62, 76, 65, 65, 74, 59, 91, 55, 66, 78, 62, 60, 100, 90, 70, 78, 71, 64, 69, 64, 68, 85, 67, 94, 69, 66, 91, 81, 71, 76, 72, 78, 75, 59, 56, 85, 59, 84, 82, 59, 96, 85, 83, 76, 80, 64, 66, 71, 57, 86, 60, 76, 87, 67, 77, 90, 92, 75, 80, 70, 72, 73, 65, 89, 77, 75, 93, 64, 74, 100, 100, 91, 81, 75, 70, 80, 67, 59, 87, 65, 85, 65, 66, 100, 92, 91, 94, 91, 84, 81, 74, 62, 89, 72, 97, 90, 75, 99, 90, 93, 79, 85, 70, 72, 76, 63, 89, 64, 81, 83, 60, 54, 96, 87, 65, 76, 66, 64, 75, 65, 65, 85, 68, 91, 70, 64, 94, 91, 78, 80, 76, 66, 77, 65, 63, 94, 60, 77, 80, 59, 91, 75, 72, 64, 75, 67, 72, 71, 65, 81, 56, 70, 81, 61, 73, 92, 83, 71, 78, 68, 64, 68, 59, 77, 74, 66, 83, 65, 68, 97, 93, 78, 82, 80, 74, 81, 74, 80, 92, 72, 91, 76, 60, 93, 100, 90, 77, 75, 66, 74, 67, 56, 91, 64, 80, 85, 68, 94, 89, 93, 81, 91, 87, 79, 81, 74, 94, 75, 91, 95, 73, 85, 100, 100, 84, 91, 76, 74, 83, 71, 67, 86, 64, 80, 62, 57, 55, 49, 43, 45, 47, 47, 49, 44, 45, 54, 47, 55, 51, 51, 50, 63, 56, 55, 61, 50, 58, 63, 53, 54, 49, 53, 53, 49, 42, 61, 59, 53, 71, 57, 74, 94, 62, 66, 67, 54, 68, 68, 72, 79, 92, 71, 71, 67, 53, 87, 64, 59, 55, 49, 54, 47, 41, 37, 32, 26, 22, 17, 13, 9, 7, 4, 2, 0];
