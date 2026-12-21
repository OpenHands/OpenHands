// @vitest-environment node
import { ESLint } from "eslint";
import { describe, expect, it } from "vitest";

const eslint = new ESLint();
const arbitrary =
  'export function Probe() { return <div className="w-[123px]" />; }';
const severities = async (source: string, filePath: string) => {
  const [result] = await eslint.lintText(source, { filePath });
  expect(result.fatalErrorCount).toBe(0);
  return result.messages
    .filter((message) => message.ruleId === "shadcn/no-arbitrary-values")
    .map((message) => message.severity);
};

describe("Canvas arbitrary-value guard adoption", () => {
  it.each([
    "src/components/features/conversation-panel/cloud-new-conversation-menu.tsx",
    "src/components/features/sidebar/mars-session-panel.tsx",
    "src/components/features/conversation/conversation-name-context-menu.tsx",
    "src/components/features/conversation-panel/local-new-conversation-menu.tsx",
    "src/components/features/conversation/conversation-git-actions-menu.tsx",
    "src/components/features/conversation/conversation-overview-context-menu.tsx",
    "src/components/features/conversation/conversation-tabs/conversation-tabs-context-menu.tsx",
    "src/components/features/conversation/conversation-overview-toggle.tsx",
    "src/components/features/conversation/conversation-tabs/conversation-tabs.tsx",
    "src/components/shared/modals/modal-backdrop.tsx",
    "src/components/features/backends/environment-switch-overlay.tsx",
    "src/components/features/backends/manage-backends-modal.tsx",
    "src/components/features/chat/components/context-window-meter.tsx",
    "src/components/features/conversation-panel/conversation-panel-wrapper.tsx",
    "src/components/features/sidebar/sidebar.tsx",
    "src/components/features/sidebar/sidebar-rail-body.tsx",
    "src/components/features/conversation-panel/conversation-panel.tsx",
    "src/components/features/conversation-panel/exit-conversation-modal.tsx",
    "src/components/features/projects/project-sidebar/project-sidebar.tsx",
    "src/components/features/sidebar/sidebar-projects.tsx",
    "src/components/features/conversation/conversation-name-with-status.tsx",
    "src/components/features/command-menu/command-menu.tsx",
    "src/components/features/automations/detail/run-logs-modal.tsx",
    "src/components/features/backends/backend-version.tsx",
    "src/components/features/settings/settings-nav-header.tsx",
    "src/utils/settings-list-classes.ts",
    "src/components/features/settings/settings-switch.tsx",
    "src/components/features/settings/meta-llm-profiles/meta-profile-actions-menu.tsx",
    "src/components/features/settings/backend-synced-settings-badge.tsx",
    "src/components/features/settings/agent-canvas-update-card.tsx",
    "src/components/features/settings/agent-canvas-version-modal.tsx",
    "src/components/features/settings/agent-canvas-version-tile.tsx",
    "src/routes/agent-settings.tsx",
    "src/components/features/settings/acp-credentials-section.tsx",
    "src/components/features/settings/llm-profiles/profile-row.tsx",
    "src/utils/custom-toast-handlers.tsx",
    "src/utils/form-control-classes.ts",
    "src/components/features/conversation-panel/conversation-card/conversation-card-preview.tsx",
    "src/components/features/conversation/conversation-overview-panel.tsx",
    "src/components/features/chat/btw-messages.tsx",
    "src/components/features/conversation/conversation-overview-drawer.tsx",
    "src/ui/pre.tsx",
    "src/components/conversation-events/chat/event-message-components/corrective-nudge-message.tsx",
    "src/routes/launch.tsx",
    "src/components/features/chat/chat-status-indicator.tsx",
    "src/components/features/chat/components/context-window-ring.tsx",
    "src/components/features/chat/user-message-body.tsx",
    "src/components/features/chat/change-agent-button.tsx",
    "src/components/features/chat/chat-message.tsx",
    "src/components/features/chat/components/chat-input-field.tsx",
    "src/components/features/onboarding/steps/say-hello-step.tsx",
    "src/components/features/chat/components/chat-input-container.tsx",
    "src/components/features/chat/components/chat-input-actions.tsx",
    "src/components/features/chat/components/chat-input-model.tsx",
    "src/components/features/chat/plan-preview.tsx",
    "src/components/features/conversation/conversation-main/conversation-main.tsx",
    "src/components/features/chat/drag-over.tsx",
    "src/components/features/images/image-lightbox.tsx",
    "src/components/features/mcp-page/custom-server-editor.tsx",
    "src/components/features/onboarding/steps/say-hello-step.tsx",
    "src/components/features/onboarding/steps/setup-llm-step.tsx",
    "src/components/features/chat/git-control-bar-branch-button.tsx",
    "src/components/features/chat/git-control-bar-repo-button.tsx",
    "src/components/features/chat/workspace-mode-selector.tsx",
    "src/components/features/chat/chat-markdown-path-code.tsx",
    "src/components/features/markdown/code.tsx",
    "src/components/shared/horizontal-scroll-fade.tsx",
    "src/components/features/markdown/markdown-table-scroll.tsx",
    "src/components/features/diff-viewer/commit-row.tsx",
    "src/components/features/diff-viewer/uncommitted-changes-row.tsx",
    "src/components/features/diff-viewer/editor-container.tsx",
    "src/components/features/files-tab/file-quick-row.tsx",
    "src/components/features/files-tab/workspace-file-discovery-settings.tsx",
    "src/components/features/automations/recommended-automations-rail.tsx",
    "src/components/features/automations/automation-view-toggle.tsx",
    "src/components/features/automations/dashboard/automations-dashboard-controls.tsx",
    "src/components/features/automations/detail/run-phase.tsx",
    "src/components/features/conversation-panel/conversation-card/conversation-card.tsx",
    "src/utils/hover-reveal-classes.ts",
    "src/components/conversation-events/chat/task-tracking/task-list-section.tsx",
    "src/components/features/chat/tool-visualizers/primitives/markdown-file-preview.tsx",
    "src/components/features/conversation-panel/skills-modal-section.tsx",
    "src/components/features/home/featured-automations/pinned-automation-card.tsx",
    "src/components/features/home/featured-automations/automation-run-activity-sparkline.tsx",
    "src/components/features/home/home-chat-launcher.tsx",
    "src/components/features/chat/components/chat-input-llm-profile-picker.tsx",
    "src/components/features/settings/agent-profiles/agent-profiles-local-view.tsx",
    "src/components/features/markdown/headings.tsx",
    "src/components/features/mcp-page/mcp-logo-stack-badge.tsx",
    "src/components/features/mcp-logo-badge.tsx",
    "src/components/features/settings/llm-settings/openai-subscription-auth-card.tsx",
    "src/components/features/skills/skill-icon-badge.tsx",
    "src/components/features/skills/build-skill-pills.tsx",
    "src/components/shared/buttons/circle-plus-check-toggle.tsx",
    "src/routes/device-verify.tsx",
    "src/routes/project.tsx",
    "src/utils/modal-classes.ts",
    "src/components/shared/risk-alert.tsx",
    "src/components/features/chat/message-reactions.tsx",
  ])("rejects an arbitrary value in migrated owner %s", async (filePath) => {
    const source = filePath.endsWith(".ts")
      ? 'import { cn } from "#/utils/utils"; export const probe = cn("w-[123px]");'
      : arbitrary;
    expect(await severities(source, filePath)).toEqual([2]);
  });

  it.each(["src/routes/geometry-probe.tsx", "src/ui/geometry-probe.tsx"])(
    "rejects arbitrary values in a new route or primitive %s",
    async (filePath) => {
      expect(await severities(arbitrary, filePath)).toEqual([2]);
    },
  );

  it("accepts the adopted named recipes and tokens", async () => {
    expect(
      await severities(
        'export function Probe() { return <div className="command-menu-panel menu-caption-text text-2xs z-60" />; }',
        "src/components/features/command-menu/command-menu.tsx",
      ),
    ).toEqual([]);
  });
});

describe("Shared class-recipe arbitrary-value policy", () => {
  it.each([
    "src/utils/status-tone-classes.ts",
    "src/utils/extension-module-card-classes.ts",
    "src/utils/settings-like-page-layout-classes.ts",
    "src/utils/form-control-classes.ts",
    "src/utils/new-recipe-classes.ts",
  ])("rejects off-token values in exported recipes in %s", async (filePath) => {
    expect(
      await severities(
        'export const recipe = "w-[137px] bg-[#123456] [scrollbar-gutter:stable]";',
        filePath,
      ),
    ).toEqual([2, 2, 2]);
    expect(
      await severities(
        'export const recipe = "w-full bg-surface data-[state=open]:w-full @min-[600px]:grid-cols-2";',
        filePath,
      ),
    ).toEqual([]);
  });
});

describe("Loading and activity definition-site policy", () => {
  it.each([
    "src/components/features/automations/setup/setup-field.tsx",
    "src/components/features/backends/managed-agents/managed-agents-labels.ts",
    "src/components/features/home/featured-automations/automation-run-activity-metrics.ts",
    "src/components/features/chat/chat-messages-skeleton.tsx",
  ])("rejects hidden arbitrary recipes in %s", async (filePath) => {
    expect(
      await severities(
        'export const recipes = { active: "shadow-[0_0_24px_black]", widths: ["w-[25%]"] };',
        filePath,
      ),
    ).toEqual([2, 2]);
    expect(
      await severities(
        'export const recipes = { active: "shadow-session-ready", width: "w-chat-skeleton-25", tag: "pending" };',
        filePath,
      ),
    ).toEqual([]);
    expect(
      await severities(
        'export const programData = "w-[25%]";',
        filePath.replace(/[^/]+$/, "unrelated-program-data.ts"),
      ),
    ).toEqual([]);
  });
});

// Former legacy owners and their new siblings now share the error default.
describe("Arbitrary-value default and former legacy siblings", () => {
  it.each([
    "src/components/features/conversation-panel/new-owner.tsx",
    "src/components/features/sidebar/new-owner.tsx",
    "src/components/shared/new-owner.tsx",
  ])(
    "rejects an arbitrary value in former legacy sibling %s",
    async (filePath) => {
      expect(await severities(arbitrary, filePath)).toEqual([2]);
    },
  );

  it("rejects an arbitrary value in an existing clean owner outside the former adoption list", async () => {
    expect(
      await severities(arbitrary, "src/components/shared/navigation-link.tsx"),
    ).toEqual([2]);
  });
});

describe("Canvas App DOM class recipes", () => {
  it("rejects arbitrary classes assigned through DOM APIs at their owner", async () => {
    expect(
      await severities(
        'const button = document.createElement("button"); button.className = "text-[var(--oh-accent-foreground)]";',
        "src/extensions/canvas-extension-app-view.ts",
      ),
    ).toEqual([2]);
  });
});
