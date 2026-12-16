import { readdirSync, lstatSync, readFileSync, realpathSync } from "node:fs";
import { join } from "node:path";

// Only reviewed public files from the pinned extension package are shipped.
const shared = [
  "canvas-extension.json",
  "README.md",
  "package.json",
  "LICENSE",
  "build.mjs",
];
const appPaths = {
  whiteboard: [
    ...shared,
    "src/board.jsx",
    "src/extension.js",
    "src/picker.js",
    "src/store.js",
    "extension.js",
  ],
  "kanban-manager": [
    ...shared,
    "src/board.css",
    "src/extension.js",
    "src/live.js",
    "src/manager.js",
    "src/managerchat.js",
    "src/markup.js",
    "src/setup.css",
    "src/store.js",
    "src/automation/main.py",
    "src/automation/vibectl.py",
    "src/automation/vibestore.py",
    "extension.js",
  ],
  vscode: [
    "canvas-extension.json",
    "README.md",
    "extension.js",
    "scripts/package.mjs",
    "scripts/smoke_backend.py",
  ],
};

const slug = /^[a-zA-Z0-9][a-zA-Z0-9_-]*$/;
const resource =
  /^(?:(?:skills\/[\w-]+\/)?(?:SKILL\.md|README\.md|LICENSE(?:\.txt)?|NOTICE|action\.yml|\.plugin\/plugin\.json|(?:commands|themes|references)\/[\w-]+\.md|scripts\/[\w-]+\.(?:py|ts|mjs|cjs|sh)|workflows\/[\w-]+\.yml))$/;
const script =
  /^(skills|plugins)\/[\w-]+\/scripts\/[\w-]+\.(py|sh|ts|mjs|cjs)$/;

function list(root: string, folder: string, depth = 0): string[] {
  const dir = join(root, folder);
  try {
    if (realpathSync(dir) !== dir) return [];
    const entries = readdirSync(dir, { withFileTypes: true });
    const paths: string[] = [];
    for (const entry of entries.slice(0, 256)) {
      if (entry.isFile()) paths.push(entry.name);
      if (
        entry.isDirectory() &&
        depth < 4 &&
        (slug.test(entry.name) || entry.name === ".plugin")
      ) {
        const nested = list(root, `${folder}/${entry.name}`, depth + 1);
        paths.push(...nested.map((path) => `${entry.name}/${path}`));
      }
    }
    return paths;
  } catch {
    return [];
  }
}

interface Preview {
  path: string;
  repoPath: string;
  sizeBytes: number;
  content: string | null;
  built: boolean;
}

export function readMarketplaceFiles(packageRoot: string) {
  const root = realpathSync(packageRoot);
  const result: { key: string; files: Preview[] }[] = [];
  function add(key: string, folder: string, paths: string[]) {
    let remaining = 320 * 1024;
    const files: Preview[] = [];
    function read(path: string, repoPath: string) {
      if (files.length >= 40) return;
      const file = join(root, repoPath);
      try {
        const stat = lstatSync(file);
        if (!stat.isFile() || realpathSync(file) !== file) return;
        const built = path === "extension.js" && key !== "app:vscode";
        let content = null;
        if (!built && stat.size <= Math.min(remaining, 64 * 1024)) {
          const bytes = readFileSync(file);
          if (!bytes.includes(0)) {
            content = new TextDecoder("utf-8", { fatal: true }).decode(bytes);
            remaining -= bytes.length;
          }
        }
        files.push({ path, repoPath, sizeBytes: stat.size, content, built });
      } catch {
        // A package revision may omit optional resources.
      }
    }
    for (const path of paths) read(path, `${folder}/${path}`);
    if (key.startsWith("automation:") && files[0]?.content) {
      const manifest = JSON.parse(files[0].content);
      const sources = manifest.setup?.bundle?.files ?? {};
      for (const [path, source] of Object.entries(sources)) {
        if (
          /^[\w-]+\.(py|sh|ts|mjs|cjs)$/.test(path) &&
          typeof source === "string" &&
          script.test(source)
        )
          read(path, source);
      }
    }
    if (files.length) result.push({ key, files });
  }
  for (const [name, paths] of Object.entries(appPaths))
    add(`app:${name}`, `apps/${name}`, paths);
  for (const kind of ["skill", "plugin"]) {
    const primary = kind === "skill" ? "SKILL.md" : ".plugin/plugin.json";
    const groups = new Map<string, string[]>();
    for (const path of list(root, `${kind}s`)) {
      const [name] = path.split("/");
      const paths = groups.get(name) ?? [];
      paths.push(path);
      groups.set(name, paths);
    }
    for (const [name, paths] of groups) {
      if (!slug.test(name)) continue;
      const relative = paths
        .map((path) => path.slice(name.length + 1))
        .filter((path) => resource.test(path));
      if (relative.includes(primary))
        add(`${kind}:${name}`, `${kind}s/${name}`, [
          primary,
          ...relative.filter((p) => p !== primary).sort(),
        ]);
    }
  }
  for (const path of list(root, "integrations/catalog")) {
    if (/^[\w-]+\.json$/.test(path))
      add(`mcp:${path.slice(0, -5)}`, "integrations/catalog", [path]);
  }
  for (const path of list(root, "automations/catalog")) {
    const [name] = path.split("/");
    if (slug.test(name) && path === `${name}/manifest.json`)
      add(`automation:${name}`, `automations/catalog/${name}`, [
        "manifest.json",
      ]);
  }
  return result;
}

export function marketplaceFilesPlugin(root: string) {
  const id = "virtual:marketplace-files";
  const modules = new Map<string, string>();
  return {
    name: "marketplace-files",
    resolveId(source: string) {
      return source === id || modules.has(source) ? `\0${source}` : null;
    },
    load(source: string) {
      if (source !== `\0${id}`) return modules.get(source.slice(1)) ?? null;
      const loaders = readMarketplaceFiles(root).map(({ key, files }) => {
        const chunk = `${id}/${key.replace(":", "-")}.js`;
        modules.set(chunk, `export default ${JSON.stringify(files)}`);
        return `${JSON.stringify(key)}: () => import(${JSON.stringify(chunk)}).then(m => m.default)`;
      });
      return `export default {${loaders.join(",")}}`;
    },
  };
}
