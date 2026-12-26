import { rmSync } from "node:fs";

// On Windows a closing MCP process may still own its working directory
// briefly after stdio closes. Yield between attempts so exit can complete.
export async function removeServerDirectory(dir: string): Promise<void> {
    for (let attempt = 0; ; attempt++) {
        try {
            rmSync(dir, { recursive: true, force: true });
            return;
        } catch (error) {
            const code = (error as NodeJS.ErrnoException).code;
            if (attempt >= 20 || (code !== "EBUSY" && code !== "EPERM" && code !== "ENOTEMPTY")) throw error;
            await Bun.sleep(100);
        }
    }
}
