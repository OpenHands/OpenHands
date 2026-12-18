import { http, HttpResponse } from "msw";
import { FILE_SERVICE_HANDLERS } from "./file-service-handlers";
import { SECRETS_HANDLERS } from "./secrets-handlers";
import {
  AGENT_PROFILES_HANDLERS,
  resetMockAgentProfiles,
  seedMockAgentProfiles,
} from "./agent-profiles-handlers";
import { GIT_REPOSITORY_HANDLERS } from "./git-repository-handlers";
import {
  SETTINGS_HANDLERS,
  MOCK_DEFAULT_USER_SETTINGS,
  resetTestHandlersMockSettings,
} from "./settings-handlers";
import { CONVERSATION_HANDLERS } from "./conversation-handlers";
import { AUTH_HANDLERS } from "./auth-handlers";
import { FEEDBACK_HANDLERS } from "./feedback-handlers";
import { ANALYTICS_HANDLERS } from "./analytics-handlers";
import {
  AUTOMATION_HANDLERS,
  resetAutomationMockData,
} from "./automation-handlers";
import { MCP_HANDLERS } from "./mcp-handlers";
import { META_PROFILES_HANDLERS } from "./meta-profiles-handlers";
import {
  WORKSPACES_HANDLERS,
  resetMockWorkspaces,
} from "./workspaces-handlers";
import {
  CANVAS_EXTENSIONS_HANDLERS,
  resetCanvasExtensionsMockData,
} from "./canvas-extensions-handlers";

import { PROJECTS_HANDLERS, resetMockProjects } from "./projects-handlers";

export const handlers = [
  // Mock mode has no repository service. Use Canvas's bundled catalog fallback.
  http.get("*/api/marketplaces", () => new HttpResponse(null, { status: 404 })),
  ...FILE_SERVICE_HANDLERS,
  ...SECRETS_HANDLERS,
  ...AGENT_PROFILES_HANDLERS,
  ...GIT_REPOSITORY_HANDLERS,
  ...SETTINGS_HANDLERS,
  ...CONVERSATION_HANDLERS,
  ...AUTH_HANDLERS,
  ...FEEDBACK_HANDLERS,
  ...ANALYTICS_HANDLERS,
  ...AUTOMATION_HANDLERS,
  ...MCP_HANDLERS,
  ...META_PROFILES_HANDLERS,
  ...WORKSPACES_HANDLERS,
  ...CANVAS_EXTENSIONS_HANDLERS,
  ...PROJECTS_HANDLERS,
];

export {
  MOCK_DEFAULT_USER_SETTINGS,
  resetTestHandlersMockSettings,
  resetAutomationMockData,
  resetMockWorkspaces,
  resetCanvasExtensionsMockData,
  resetMockProjects,
};

export {
  AGENT_PROFILES_HANDLERS,
  resetMockAgentProfiles,
  seedMockAgentProfiles,
};
