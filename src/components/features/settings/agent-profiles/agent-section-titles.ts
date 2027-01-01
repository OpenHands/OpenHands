import { I18nKey } from "#/i18n/declaration";
import type { AgentSectionId } from "./agent-editor-url";

export const AGENT_SECTION_TITLE_KEYS: Record<AgentSectionId, I18nKey> = {
  identity: I18nKey.SETTINGS$AGENT_EDITOR_NAME_AND_TYPE,
  model: I18nKey.SETTINGS$AGENT_MODEL,
  router: I18nKey.SETTINGS$NAV_META_LLM,
  instructions: I18nKey.SETTINGS$AGENT_PROFILE_SYSTEM_PROMPT,
  tools: I18nKey.SETTINGS$AGENT_PROFILE_TOOLS,
  skills: I18nKey.SETTINGS$AGENT_PROFILE_SKILLS,
  mcp: I18nKey.SETTINGS$AGENT_PROFILE_MCP,
  secrets: I18nKey.SETTINGS$AGENT_PROFILE_SECRETS,
  advanced: I18nKey.SETTINGS$ADVANCED,
};
