import { LANGUAGES, languageForPath, mappedLanguage, type LanguageId } from "./code-languages.js";

const interpreters = new Map<string, LanguageId>([
    ["python", "python"], ["pypy", "python"], ["ruby", "ruby"], ["php", "php"],
    ["node", "javascript"], ["nodejs", "javascript"], ["bun", "typescript"], ["deno", "typescript"],
    ["ts-node", "typescript"], ["tsx", "tsx"], ["lua", "lua"], ["luajit", "lua"],
    ["sh", "bash"], ["bash", "bash"], ["dash", "bash"], ["ksh", "bash"], ["zsh", "bash"],
    ["pwsh", "powershell"], ["powershell", "powershell"], ["elixir", "elixir"],
    ["scala", "scala"], ["kotlin", "kotlin"], ["java", "java"],
]);

function interpreter(first: string): LanguageId | undefined {
    if (!first.startsWith("#!")) return;
    const words = first.slice(2).trim().split(/\s+/);
    let command = words.shift()?.split("/").pop();
    if (command === "env") {
        while (words.length) {
            command = words.shift()!;
            if (command === "-u" || command === "--unset") { words.shift(); continue; }
            if (!command.startsWith("-") && !command.includes("=")) break;
        }
    }
    const name = command?.split("/").pop()?.replace(/[\d.]+$/, "");
    return name ? interpreters.get(name) : undefined;
}

// Recognize editor hints only in comments. Never execute an interpreter or evaluate a modeline.
function modeline(head: string): LanguageId | undefined {
    for (const line of head.split("\n", 2)) {
        if (!/^[ \t]*(?:#|\/\/|\/\*|--|;)/.test(line)) continue;
        const id = (/-\*-\s*(?:mode:\s*)?([\w+#-]+)(?=\s*(?:;|-\*-))/i.exec(line)
            ?? /\b(?:vi|vim|ex):.*?\b(?:ft|filetype|syntax)=([\w+#-]+)/i.exec(line))?.[1].toLowerCase();
        if (!id) continue;
        if (Object.hasOwn(LANGUAGES, id)) return id as LanguageId;
        if (id === "c++") return "cpp";
        if (id === "c#") return "csharp";
        return interpreters.get(id) ?? languageForPath("file." + id);
    }
}

function scriptLanguage(s: string, hint?: LanguageId): LanguageId {
    if (/(?:\breturn\s*|=>\s*|=\s*)\(?\s*<(?:[A-Za-z][\w.:-]*[^<>\n]*>|>)/.test(s)) return "tsx";
    if (/^[ \t]*(?:export\s+)?(?:declare\s+)?(?:interface\s+\w+|type\s+\w+\s*[<=]|enum\s+\w+)|\)\s*:\s*[\w{[][^;\n]*?(?:=>|\{)|(?:\(|(?:const|let|var)\s+)\s*\w+\??\s*:\s*[\w[]/m.test(s)) {
        return hint === "tsx" ? hint : "typescript";
    }
    return hint === "typescript" || hint === "tsx" ? hint : "javascript";
}

// Bounded, language-specific cues nominate one grammar. Generic tokens ("class",
// "return", braces) alone are too weak to turn prose into graph entries.
function syntax(s: string, hint?: LanguageId): LanguageId | undefined {
    if (/^[ \t]*<\?php\b/im.test(s)) return "php";
    if (/^[ \t]*(?:import\s+.+\s+from\s+["']|export\s+(?:default\s+)?(?:async\s+)?(?:function|class|const|let)\s+)/m.test(s)) {
        return scriptLanguage(s, hint);
    }
    if (/^[ \t]*(?:defmodule|defprotocol|defimpl)\s+\S+.*\bdo\b|^[ \t]*defp?\s+\w+[!?]?[^\n]*\bdo\b/m.test(s)) return "elixir";
    if (/^[ \t]*(?:(?:async\s+)?def\s+[_\p{ID_Start}][_\p{ID_Continue}]*\s*(?:\[[^\]]+\])?\s*\([^)]*\)\s*(?:->[^:\n]+)?\s*:|class\s+[_\p{ID_Start}][_\p{ID_Continue}]*(?:\([^)]*\))?\s*:|from\s+[\w.]+\s+import\s+|import[ \t]+\w+(?:[ \t]+as[ \t]+\w+)?[ \t]*\r?$|__\w+__\s*=\s*["'])/mu.test(s)) return "python";
    if (/^[ \t]*(?:(?:pub|export|extern|inline)\s+)*fn\s+\w+\s*\([^)]*\)\s*[\w!?*[\]]+.*\{|@import\s*\("/m.test(s)) return "zig";
    if (/^[ \t]*(?:pub(?:\([^)]*\))?\s+)?(?:(?:async|unsafe|const)\s+)*(?:fn\s+\w+|impl[< ]|use\s+\w+::)|^[ \t]*let\s+mut\s+/m.test(s)) return "rust";
    if (/^[ \t]*func\s+(?:\([^)]*\)\s*)?\w+\s*[\[(]/m.test(s) || (/^package\s+\w+\s*$/m.test(s) && /^import\s+[("]/m.test(s))) return "go";
    if (/^[ \t]*(?:(?:private|public|override|internal|suspend|inline|open)\s+)*fun\s+(?:<[^>]+>\s*)?[\w.]+\s*\(/m.test(s)) return "kotlin";
    if (/\bdef\s+\w+[^\n{]*\)\s*(?::[^=\n]+)?\s*=|\b(?:object|trait|case class)\s+\w+.*\bdef\s+/.test(s)) return "scala";
    if (/^[ \t]*def\s+(?:self\.)?\w+[?!]?(?:\s|\(|$)/m.test(s) && /\bend\b/m.test(s)) return "ruby";
    if (/^[ \t]*(?:local\s+)?function\s+[\w.:]+\s*\([^)]*\)\s*[^{}\n]*\bend\b|^[ \t]*local\s+function\s+/m.test(s)
        || (/^[ \t]*function\s+[\w.:]+\s*\(/m.test(s) && /^[ \t]*end\b/m.test(s))) return "lua";
    if (/^[ \t]*(?:function|filter)\s+[\w-]+\s*(?:\([^)]*\)\s*)?\{/im.test(s)) {
        if (/^[ \t]*(?:function|filter)\s+[\w-]+\s*\{/im.test(s)) {
            return hint === "bash" || /\b(?:echo|printf)\s+/.test(s) ? "bash" : "powershell";
        }
        if (/^[ \t]*(?:param\s*\(|(?:Write|Get|Set)-\w+)|\bfunction\s+\w+-\w+\b/im.test(s)) return "powershell";
    }
    if (/^[ \t]*import\s+java\.|\b(?:System\.out|String\[\]\s+args)\b/m.test(s)) return "java";
    if (/^[ \t]*(?:using\s+[\w.]+\s*;|namespace\s+[\w.]+\s*;)|\b(?:public|private|internal)\s+(?:static\s+)?(?:string|bool|void|int|Task)\s+\w+\s*\(/m.test(s)
        && (hint !== "java" || /\b(?:using System|namespace |Console\.|string |bool |internal )/.test(s))) return "csharp";
    if (/^[ \t]*(?:package|import)\s+[\w.*]+\s*;|\b(?:public\s+)?(?:final\s+)?class\s+\w+[^{]*\{[^}]*\b(?:void|int|String|boolean)\s+\w+\s*\(/m.test(s)) {
        return hint === "csharp" ? hint : "java";
    }
    if (/^[ \t]*(?:#\s*include\s*[<"]|(?:static\s+|inline\s+|extern\s+)*(?:int|void|char|long|unsigned|float|double|bool|auto|size_t)\s+[*\s]*\w+\s*\([^)]*\)\s*\{)|\bstd::\w+|^[ \t]*namespace\s+\w+\s*\{/m.test(s)) {
        if (/\bstd::|^[ \t]*(?:namespace|template|class)\b|#\s*include\s*<\w+>/m.test(s)) return "cpp";
        if (hint === "c" || hint === "cpp") return hint;
        return /\(void\)|#\s*include\s*[<"][\w./]+\.h[>"]/.test(s) ? "c" : "cpp";
    }
    if (/^[ \t]*(?:async\s+)?(?:function\s*\*?\s*[\w$]+\s*(?:<[^>]+>)?\s*\(|(?:const|let|var)\s+[\w$]+\s*=|class\s+\w+\s*(?:extends\s+\w+\s*)?\{|(?:module\.)?exports(?:\.\w+)*\s*=|export\s+(?:default\s+)?\{|(?:export\s+)?(?:interface\s+\w+|type\s+\w+\s*[<=]|enum\s+\w+))/m.test(s)) {
        return scriptLanguage(s, hint);
    }
    if (/^[ \t]*(?:[\w.-]+\s*\(\s*\)\s*\{|export\s+\w+=|set\s+-[euxo]+\b)/m.test(s)) return "bash";
    return;
}

export function declaredLanguage(source: string): LanguageId | undefined {
    const header = source.slice(0, 512).replace(/^\uFEFF/, "");
    if (!header.startsWith("#!") && !header.includes("-*-") && !header.includes(":")) return;
    return interpreter(header.split("\n", 1)[0]) ?? modeline(header);
}

export function detectLanguage(path: string, source: string, indexed?: LanguageId): LanguageId | undefined {
    const override = mappedLanguage(path);
    if (override) return override;
    const hint = indexed ?? languageForPath(path);
    return declaredLanguage(source) ?? inferSyntax(source, hint);
}

export function inferSyntax(source: string, hint?: LanguageId): LanguageId | undefined {
    const head = source.slice(0, 8192).replace(/^\uFEFF/, "");
    if (/^\s*(?:\{\s*"|\[\s*[{"]|<!doctype\s|<html\b)/i.test(head)) return hint;
    // A module docstring may include Markdown fences or reStructuredText
    // underlines. Ignore those when looking for declarations after it.
    const code = head.replace(/^(?:[ \t]*(?:#[^\n]*)?\r?\n)*[ \t]*(?:"""[\s\S]*?"""|\x27{3}[\s\S]*?\x27{3})/, "");
    if (/^[ \t]*(?:\x60{3}|~~~)/m.test(code)) return hint;
    return syntax(code, hint) ?? hint;
}
