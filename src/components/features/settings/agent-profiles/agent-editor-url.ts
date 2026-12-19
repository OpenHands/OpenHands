export const AGENT_SECTION_IDS = [
  "identity",
  "model",
  "router",
  "instructions",
  "tools",
  "skills",
  "mcp",
  "secrets",
  "advanced",
] as const;

export type AgentSectionId = (typeof AGENT_SECTION_IDS)[number];

/** Which agent the editor is on; null shows the list. */
export type AgentEditorTarget =
  { mode: "create" } | { mode: "edit"; name: string };

const AGENT_PARAM = "agent";
const CREATE_PARAM = "new";
const OPEN_PARAM = "open";

const CREATE_SECTIONS: AgentSectionId[] = ["identity", "model"];

export function readAgentEditorTarget(
  search: string | undefined,
): AgentEditorTarget | null {
  const params = new URLSearchParams(search);
  const name = params.get(AGENT_PARAM);
  if (name) return { mode: "edit", name };
  return params.has(CREATE_PARAM) ? { mode: "create" } : null;
}

export function readOpenSections(
  search: string | undefined,
  target: AgentEditorTarget | null,
): AgentSectionId[] {
  const stored = new URLSearchParams(search).get(OPEN_PARAM);
  if (stored === null) return target?.mode === "create" ? CREATE_SECTIONS : [];
  const open = stored.split(",");
  return AGENT_SECTION_IDS.filter((id) => open.includes(id));
}

export function agentEditorPath(
  path: string,
  target: AgentEditorTarget | null,
  openSections?: readonly AgentSectionId[],
): string {
  if (!target) return path;
  const params = new URLSearchParams(
    target.mode === "edit"
      ? { [AGENT_PARAM]: target.name }
      : { [CREATE_PARAM]: "1" },
  );
  if (openSections && (openSections.length > 0 || target.mode === "create"))
    params.set(OPEN_PARAM, openSections.join(","));
  return `${path}?${params.toString()}`;
}

/** True while two URLs show the same agent, whichever sections are open. */
export function isSameAgentEditor(
  current: string | undefined,
  next: string | undefined,
): boolean {
  const a = readAgentEditorTarget(current);
  const b = readAgentEditorTarget(next);
  if (a?.mode === "edit" && b?.mode === "edit") return a.name === b.name;
  return a?.mode === b?.mode;
}
