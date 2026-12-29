import {
  AgentBrandIcon,
  type AgentBrandIconKind,
} from "#/components/shared/agent-brand-icon";
import {
  ACP_PROVIDER_FALLBACK_ICON,
  resolveAcpProviderIcon,
} from "#/constants/acp-providers";
import { WELL_KNOWN_DEFAULT_AGENT_PROFILE_NAME } from "#/api/agent-profiles-service/agent-profiles-service.api";
import { cn } from "#/utils/utils";

/**
 * Visual style for agent marks in the composer and profile menus.
 * - `"brand-auto"`: Renders shipped brand SVG marks (OpenHands, Claude Code,
 *   Codex, Gemini, OpenCode, Pi) and falls back to a 1–2 letter monogram for
 *   custom profiles.
 * - `"monogram"`: Always renders the 1–2 letter monogram tile (e.g. `OH`, `PR`).
 */
export type AgentMarkStyle = "brand-auto" | "monogram";

export interface AgentProfileMarkDescriptor {
  name?: string | null;
  agentKind?: "openhands" | "acp" | null;
  acpServer?: string | null;
}

const DEFAULT_OPENHANDS_MONOGRAM = "OH";

function inferAcpBrandFromName(name: string): AgentBrandIconKind | null {
  const normalized = name.trim().toLowerCase();
  if (!normalized) return null;
  if (normalized.includes("claude")) return "claude-code";
  if (normalized.includes("codex")) return "codex";
  if (normalized.includes("gemini")) return "gemini";
  if (normalized.includes("opencode") || normalized.includes("open code")) {
    return "opencode";
  }
  if (/^pi(?:\b|[\s_-])/.test(normalized)) return "pi";
  return null;
}

/**
 * Resolves a shipped brand icon when the profile matches OpenHands or a known
 * ACP provider; returns `null` for custom profiles so callers fall back to a
 * 1–2 letter monogram badge.
 */
export function resolveAgentProfileBrand({
  name,
  agentKind,
  acpServer,
}: AgentProfileMarkDescriptor): AgentBrandIconKind | null {
  if (agentKind === "acp") {
    if (acpServer) {
      const resolved = resolveAcpProviderIcon(acpServer);
      if (resolved !== ACP_PROVIDER_FALLBACK_ICON) return resolved;
    }
    return name ? inferAcpBrandFromName(name) : null;
  }

  const normalized = name?.trim().toLowerCase() ?? "";
  if (
    !normalized ||
    normalized === WELL_KNOWN_DEFAULT_AGENT_PROFILE_NAME ||
    normalized === "openhands"
  ) {
    return "openhands";
  }
  return null;
}

/**
 * Derives a deterministic 1–2 character monogram from a profile name
 * (e.g. `"PR Reviewer"` → `"PR"`, `"Default"` → `"OH"`, `"Codex"` → `"CO"`).
 */
export function deriveAgentProfileMonogram(
  name?: string | null,
  agentKind?: "openhands" | "acp" | null,
): string {
  const trimmed = name?.trim() ?? "";
  const normalized = trimmed.toLowerCase();
  if (
    !trimmed ||
    (agentKind !== "acp" &&
      (normalized === WELL_KNOWN_DEFAULT_AGENT_PROFILE_NAME ||
        normalized === "openhands"))
  ) {
    return DEFAULT_OPENHANDS_MONOGRAM;
  }

  const parts = trimmed.split(/[\s/_-]+/).filter(Boolean);
  if (parts.length >= 2) {
    return `${parts[0][0]}${parts[1][0]}`.toUpperCase();
  }
  return trimmed.slice(0, 2).toUpperCase();
}

export interface AgentProfileMarkProps extends AgentProfileMarkDescriptor {
  markStyle?: AgentMarkStyle;
  size?: number;
  className?: string;
  "data-testid"?: string;
}

/**
 * Renders either the shipped brand mark (OpenHands / ACP provider) or a crisp
 * 1–2 letter monogram fallback badge for custom agent profiles.
 */
export function AgentProfileMark({
  name,
  agentKind,
  acpServer,
  markStyle = "brand-auto",
  size = 13,
  className,
  "data-testid": testId,
}: AgentProfileMarkProps) {
  const brand =
    markStyle === "brand-auto"
      ? resolveAgentProfileBrand({ name, agentKind, acpServer })
      : null;

  if (brand) {
    return (
      <AgentBrandIcon
        kind={brand}
        size={size}
        className={className}
        data-testid={testId}
      />
    );
  }

  const monogram = deriveAgentProfileMonogram(name, agentKind);

  return (
    <span
      data-testid={testId ?? "agent-profile-monogram"}
      aria-hidden
      className={cn(
        "inline-flex h-4.5 min-w-4.5 shrink-0 items-center justify-center rounded bg-contrast/10 px-1 font-mono text-3xs font-semibold leading-none text-contrast",
        className,
      )}
    >
      {monogram}
    </span>
  );
}
