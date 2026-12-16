import loaders from "virtual:marketplace-files";
import { skipToken, useQuery } from "@tanstack/react-query";
import { MARKETPLACES_QUERY_KEYS } from "#/hooks/query/query-keys";
import { bundledEntryKey } from "#/utils/default-marketplace-catalog";
import { SKILLS_CATALOG } from "@openhands/extensions/skills";
import {
  getTemplateTriggerKinds,
  isRecommendedAutomation,
} from "#/utils/automation-catalog";
import { isIntegrationCatalogEntry } from "#/utils/mcp-marketplace-utils";
import type {
  CatalogEntry,
  CatalogKind,
  MarketplaceSource,
} from "#/types/marketplaces";

export interface NormalizedGitProvenance {
  /** Clean `owner/repo` or sanitized marketplace identifier; never a host filesystem path. */
  repoLabel: string;
  /** Relative path within the repository (e.g. `apps/kanban-manager`), if known. */
  relativePath: string | null;
  /** Branch, tag or default ref label. */
  ref: string | null;
  /** Shortened commit hash when resolved_ref is available. */
  shortCommit: string | null;
  /** Browsable repository root URL when hosted on a web Git host. */
  repoUrl: string | null;
  /** Browsable folder/file URL when both repoUrl and relativePath exist. */
  browseUrl: string | null;
  /** True when the source string was a local path that we intentionally sanitized. */
  isLocalPath: boolean;
}

export interface EntryHighlight {
  labelKey:
    | "transport"
    | "auth"
    | "requirements"
    | "category"
    | "triggers"
    | "license"
    | "stage"
    | "surface"
    | "version"
    | "setupTime"
    | "execution"
    | "source";
  value: string;
}

export interface EntryFilePreview {
  path: string;
  sizeBytes: number;
  content: string | null;
  built?: boolean;
  synthetic?: boolean;
  githubUrl: string | null;
}

export interface EntryPermissionItem {
  id: string;
  scopeKey: "execution" | "trust" | "requirements" | "transport" | "token";
  level: "safe" | "warn" | "info";
  detail: string;
}

export interface AppTileTheme {
  iconKey: "kanban" | "vscode" | "whiteboard" | "generic";
  bgToken: string;
  accentToken: string;
}

const DEFAULT_EXTENSIONS_REPO = "OpenHands/extensions";

const APP_THEMES: Record<string, AppTileTheme> = {
  "kanban-manager": {
    iconKey: "kanban",
    bgToken: "var(--oh-marketplace-app-kanban)",
    accentToken: "var(--oh-marketplace-app-kanban)",
  },
  vscode: {
    iconKey: "vscode",
    bgToken: "var(--oh-marketplace-app-vscode)",
    accentToken: "var(--oh-marketplace-app-vscode)",
  },
  whiteboard: {
    iconKey: "whiteboard",
    bgToken: "var(--oh-marketplace-app-whiteboard)",
    accentToken: "var(--oh-marketplace-app-whiteboard)",
  },
};

const FALLBACK_APP_TOKENS = [
  "var(--oh-marketplace-app-kanban)",
  "var(--oh-marketplace-app-whiteboard)",
  "var(--oh-marketplace-app-vscode)",
  "var(--oh-marketplace-app-amber)",
  "var(--oh-marketplace-app-rose)",
];

function hashString(input: string): number {
  let hash = 0;
  for (let i = 0; i < input.length; i += 1) {
    hash = (hash * 31 + input.charCodeAt(i)) >>> 0;
  }
  return hash;
}

export function getAppTileTheme(name: string): AppTileTheme {
  const known = APP_THEMES[name];
  if (known) return known;
  const token =
    FALLBACK_APP_TOKENS[hashString(name) % FALLBACK_APP_TOKENS.length];
  return {
    iconKey: "generic",
    bgToken: token,
    accentToken: token,
  };
}

/**
 * Returns a CSS color expression (variable or catalog runtime color) for the
 * subtle ambient hero glow and Quick-Peek accent bar. Never returns raw hex
 * literals from component source.
 */
export function getEntryAccentColor(entry: CatalogEntry): string {
  if (entry.kind === "app") {
    return getAppTileTheme(entry.name).accentToken;
  }
  if (entry.kind === "mcp" && isIntegrationCatalogEntry(entry.manifest)) {
    if (entry.manifest.iconBg) {
      return entry.manifest.iconBg;
    }
  }
  return "var(--oh-border)";
}

const LOCAL_HOST_PATH_PATTERN =
  /^(\/|~\/|[a-zA-Z]:\\|\.\.?\/|file:\/\/)|node_modules\//;

function sanitizeRelativePath(
  rawPath: string | null | undefined,
): string | null {
  if (!rawPath) return null;
  const trimmed = rawPath.trim();
  if (!trimmed) return null;
  const cleaned = trimmed.replace(/^\.\//, "").replace(/^\/+/, "");
  if (
    cleaned.includes("node_modules/") ||
    cleaned.startsWith("Users/") ||
    cleaned.startsWith("home/") ||
    cleaned.includes("..")
  ) {
    // Extract the package-relative tail if a host path leaked into repo_path.
    const marker = cleaned.match(
      /((?:apps|skills|plugins|mcp|integrations|automations)\/[^?#]+)$/,
    );
    return marker ? marker[1] : null;
  }
  return cleaned;
}

interface ParsedRepo {
  repoLabel: string;
  repoUrl: string | null;
  isLocalPath: boolean;
}

export function parseSourceRepository(
  rawSource: string | null | undefined,
  fallbackLabel: string,
): ParsedRepo {
  const trimmed = rawSource?.trim() ?? "";
  if (!trimmed) {
    return {
      repoLabel:
        fallbackLabel === "openhands-extensions"
          ? DEFAULT_EXTENSIONS_REPO
          : fallbackLabel,
      repoUrl:
        fallbackLabel === "openhands-extensions"
          ? `https://github.com/${DEFAULT_EXTENSIONS_REPO}`
          : null,
      isLocalPath: false,
    };
  }

  // github:owner/repo
  const ghShort = /^github:([^/\s]+\/[^/\s]+?)(?:\.git)?$/i.exec(trimmed);
  if (ghShort) {
    return {
      repoLabel: ghShort[1],
      repoUrl: `https://github.com/${ghShort[1]}`,
      isLocalPath: false,
    };
  }

  // git@github.com:owner/repo.git
  const sshMatch = /^git@([^:\s]+):([^/\s]+\/[^\s]+?)(?:\.git)?$/i.exec(
    trimmed,
  );
  if (sshMatch) {
    return {
      repoLabel: sshMatch[2],
      repoUrl: `https://${sshMatch[1]}/${sshMatch[2]}`,
      isLocalPath: false,
    };
  }

  // https://github.com/owner/repo or https://gitlab.com/group/repo
  if (/^https?:\/\//i.test(trimmed)) {
    try {
      const parsed = new URL(trimmed);
      const repoPath = parsed.pathname
        .replace(/^\/+|\/+$/g, "")
        .replace(/\.git$/, "");
      const repoLabel = repoPath || parsed.host;
      return {
        repoLabel,
        repoUrl: `${parsed.protocol}//${parsed.host}/${repoPath}`,
        isLocalPath: false,
      };
    } catch {
      // Fall through to sanitization.
    }
  }

  // Never leak local host filesystem paths (e.g. /Users/.../node_modules/...)
  if (LOCAL_HOST_PATH_PATTERN.test(trimmed)) {
    const isDefault =
      fallbackLabel === "openhands-extensions" ||
      trimmed.includes("@openhands/extensions");
    return {
      repoLabel: isDefault ? DEFAULT_EXTENSIONS_REPO : fallbackLabel,
      repoUrl: isDefault
        ? `https://github.com/${DEFAULT_EXTENSIONS_REPO}`
        : null,
      isLocalPath: true,
    };
  }

  return {
    repoLabel: trimmed,
    repoUrl: null,
    isLocalPath: false,
  };
}

function defaultRelativePathForKind(kind: CatalogKind, name: string): string {
  switch (kind) {
    case "app":
      return `apps/${name}`;
    case "mcp":
      return `integrations/catalog/${name}.json`;
    case "skill":
      return `skills/${name}`;
    case "plugin":
      return `plugins/${name}`;
    case "automation":
      return `automations/catalog/${name}`;
    default:
      return name;
  }
}

export function resolveGitProvenance(
  entry: CatalogEntry,
  sourceRecord?: MarketplaceSource | null,
): NormalizedGitProvenance {
  const rawSource =
    entry.install_source?.source ?? sourceRecord?.source ?? null;
  const parsed = parseSourceRepository(rawSource, entry.marketplace);

  const relativePath =
    sanitizeRelativePath(entry.install_source?.repo_path) ??
    sanitizeRelativePath(sourceRecord?.repo_path) ??
    (parsed.repoLabel === DEFAULT_EXTENSIONS_REPO
      ? defaultRelativePathForKind(entry.kind, entry.name)
      : null);

  const ref = entry.install_source?.ref ?? sourceRecord?.ref ?? "main";
  const shortCommit = sourceRecord?.resolved_ref
    ? sourceRecord.resolved_ref.slice(0, 7)
    : null;

  let browseUrl: string | null = parsed.repoUrl;
  if (parsed.repoUrl && relativePath) {
    const cleanRef = encodeURIComponent(ref || "main");
    browseUrl = `${parsed.repoUrl}/tree/${cleanRef}/${relativePath}`;
  }

  return {
    repoLabel: parsed.repoLabel,
    relativePath,
    ref,
    shortCommit,
    repoUrl: parsed.repoUrl,
    browseUrl,
    isLocalPath: parsed.isLocalPath,
  };
}

export function formatByteSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  const kb = bytes / 1024;
  return `${kb.toFixed(1)} KB`;
}

// An installed copy of the package the previews are built from.
const EXTENSIONS_PACKAGE_DIR =
  /[\\/]node_modules[\\/]@openhands[\\/]extensions$/;

/**
 * Key of the packaged files that are this entry's own. A server entry has them
 * only when the server's default marketplace is the installed package and the
 * entry comes from inside it: a name alone does not prove what gets installed.
 */
function packagedEntryKey(
  entry: CatalogEntry,
  sourceRecord?: MarketplaceSource | null,
) {
  const bundled = bundledEntryKey(entry);
  if (bundled) return bundled;
  if (!sourceRecord?.is_default || sourceRecord.name !== entry.marketplace) {
    return undefined;
  }
  const root = sourceRecord.source.replace(/[\\/]+$/, "");
  if (!EXTENSIONS_PACKAGE_DIR.test(root)) return undefined;
  const installedFrom = entry.install_source?.source;
  if (
    installedFrom &&
    installedFrom !== root &&
    !installedFrom.startsWith(`${root}/`) &&
    !installedFrom.startsWith(`${root}\\`)
  ) {
    return undefined;
  }
  return `${entry.kind}:${entry.name}`;
}

export function entryFileLoader(
  entry: CatalogEntry,
  sourceRecord?: MarketplaceSource | null,
) {
  const key = packagedEntryKey(entry, sourceRecord);
  return key ? loaders[key] : undefined;
}

export function catalogPreview(entry: CatalogEntry): EntryFilePreview {
  const content = JSON.stringify(
    {
      kind: entry.kind,
      name: entry.name,
      title: entry.title,
      description: entry.description,
      version: entry.version,
      tags: entry.tags,
      requires: entry.requires,
      runs_code: entry.runs_code,
    },
    null,
    2,
  );
  const sizeBytes = new TextEncoder().encode(content).length;
  return {
    path: "catalog-metadata.json",
    sizeBytes,
    content: sizeBytes <= 64 * 1024 ? content : null,
    synthetic: true,
    githubUrl: null,
  };
}

export function useEntryFiles(
  entry: CatalogEntry,
  sourceRecord?: MarketplaceSource | null,
) {
  const load = entryFileLoader(entry, sourceRecord);
  const query = useQuery({
    queryKey: MARKETPLACES_QUERY_KEYS.bundledFiles(
      packagedEntryKey(entry, sourceRecord),
    ),
    queryFn: load ?? skipToken,
    staleTime: Infinity,
    retry: false,
    meta: { disableToast: true },
  });
  if (load && query.isPending) return [];
  if (!load || !query.data?.length) return [catalogPreview(entry)];
  return query.data.map((file): EntryFilePreview => ({
    ...file,
    githubUrl: `https://github.com/${DEFAULT_EXTENSIONS_REPO}/blob/main/${file.repoPath}`,
  }));
}

export function buildEntryHighlights(
  entry: CatalogEntry,
  provenance: NormalizedGitProvenance,
): EntryHighlight[] {
  if (entry.kind === "mcp" && isIntegrationCatalogEntry(entry.manifest)) {
    const options = entry.manifest.connectionOptions ?? [];
    const transports = Array.from(
      new Set(
        options
          .map((o) => o.transport?.kind)
          .filter((v): v is NonNullable<typeof v> => Boolean(v)),
      ),
    );
    const auths = Array.from(
      new Set(
        options
          .map((o) => o.auth?.strategy)
          .filter((v): v is NonNullable<typeof v> => Boolean(v)),
      ),
    );
    return [
      {
        labelKey: "transport",
        value: transports.length > 0 ? transports.join(", ") : "mcp",
      },
      {
        labelKey: "auth",
        value: auths.length > 0 ? auths.join(", ") : "none",
      },
      {
        labelKey: "category",
        value: entry.tags[0] ?? "integration",
      },
      {
        labelKey: "source",
        value: provenance.repoLabel,
      },
    ];
  }

  if (entry.kind === "skill") {
    const bundledSkill = bundledEntryKey(entry)
      ? SKILLS_CATALOG.find((s) => s.name === entry.name)
      : undefined;
    const triggers = bundledSkill?.triggers ?? [];
    return [
      {
        labelKey: "category",
        value: bundledSkill?.category ?? entry.tags[0] ?? "general",
      },
      {
        labelKey: "triggers",
        value:
          triggers.length > 0 ? triggers.slice(0, 3).join(", ") : "on demand",
      },
      {
        labelKey: "license",
        value: bundledSkill?.license ?? "—",
      },
      {
        labelKey: "source",
        value: provenance.repoLabel,
      },
    ];
  }

  if (entry.kind === "app") {
    const isBeta =
      entry.tags.includes("beta") ||
      (typeof entry.manifest === "object" &&
        entry.manifest !== null &&
        "beta" in entry.manifest &&
        Boolean((entry.manifest as { beta?: boolean }).beta));
    return [
      {
        labelKey: "surface",
        value: `/extensions/${entry.name}`,
      },
      {
        labelKey: "stage",
        value: isBeta ? "Beta" : "Stable",
      },
      {
        labelKey: "version",
        value: entry.version ?? "latest",
      },
      {
        labelKey: "source",
        value: provenance.repoLabel,
      },
    ];
  }

  if (entry.kind === "automation") {
    const auto = isRecommendedAutomation(entry.manifest)
      ? entry.manifest
      : null;
    const triggers = auto ? getTemplateTriggerKinds(auto) : [];
    return [
      {
        labelKey: "triggers",
        value: triggers.length > 0 ? triggers.join(", ") : "manual",
      },
      {
        labelKey: "requirements",
        value: entry.requires.length > 0 ? entry.requires.join(", ") : "—",
      },
      {
        labelKey: "setupTime",
        value: auto?.estimatedSetupMinutes
          ? `~${auto.estimatedSetupMinutes} min`
          : "—",
      },
      {
        labelKey: "source",
        value: provenance.repoLabel,
      },
    ];
  }

  // Plugin
  return [
    {
      labelKey: "category",
      value: entry.tags[0] ?? "plugin",
    },
    {
      labelKey: "version",
      value: entry.version ?? "latest",
    },
    {
      labelKey: "requirements",
      value: entry.requires.length > 0 ? entry.requires.join(", ") : "—",
    },
    {
      labelKey: "source",
      value: provenance.repoLabel,
    },
  ];
}

export function buildEntryPermissions(
  entry: CatalogEntry,
  sourceRecord?: MarketplaceSource | null,
): EntryPermissionItem[] {
  const items: EntryPermissionItem[] = [
    {
      id: "execution",
      scopeKey: "execution",
      level: entry.runs_code ? "warn" : "safe",
      detail: entry.runs_code ? "runs_code" : "no_code",
    },
  ];

  if (sourceRecord) {
    items.push({
      id: "trust",
      scopeKey: "trust",
      level: sourceRecord.trusted ? "safe" : "warn",
      detail: sourceRecord.trusted ? "trusted" : "untrusted",
    });
    if (sourceRecord.token_secret) {
      items.push({
        id: "token",
        scopeKey: "token",
        level: "info",
        detail: sourceRecord.token_secret,
      });
    }
  }

  if (entry.requires.length > 0) {
    items.push({
      id: "requirements",
      scopeKey: "requirements",
      level: "info",
      detail: entry.requires.join(", "),
    });
  }

  if (entry.kind === "mcp" && isIntegrationCatalogEntry(entry.manifest)) {
    const transports = Array.from(
      new Set(
        (entry.manifest.connectionOptions ?? [])
          .map((o) => o.transport?.kind)
          .filter((v): v is NonNullable<typeof v> => Boolean(v)),
      ),
    );
    if (transports.length > 0) {
      items.push({
        id: "transport",
        scopeKey: "transport",
        level: transports.includes("stdio") ? "warn" : "info",
        detail: transports.join(", "),
      });
    }
  }

  return items;
}

export function getEntryExternalDocsUrl(entry: CatalogEntry): string | null {
  if (entry.kind === "mcp" && isIntegrationCatalogEntry(entry.manifest)) {
    return entry.manifest.docsUrl ?? entry.manifest.appUrl ?? null;
  }
  return null;
}
