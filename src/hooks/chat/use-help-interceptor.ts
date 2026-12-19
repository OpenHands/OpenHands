import { useCallback } from "react";
import { BUILT_IN_COMMANDS, HELP_COMMAND } from "#/utils/constants";
import { useConversationSkills } from "#/hooks/query/use-conversation-skills";
import { useSlashCommandInfoStore } from "#/stores/slash-command-info-store";
import { getSkillSlashCommands } from "#/utils/skill-slash-commands";

const HELP_PREFIX = `${HELP_COMMAND} `;

/**
 * Intercepts "/help" and renders every built-in command with its description
 * plus every skill-derived command in the chat, followed by the note that "/"
 * shows the autocomplete menu. Everything else falls through to `onSubmit`.
 * Passthrough when `conversationId` is null.
 */
export const useHelpInterceptor = (
  conversationId: string | null | undefined,
  onSubmit: (message: string) => void,
) => {
  const { data: skills, isLoading } = useConversationSkills();
  const addInfo = useSlashCommandInfoStore((s) => s.addInfo);

  return useCallback(
    (message: string) => {
      const trimmed = message.trim();
      const isHelp =
        trimmed === HELP_COMMAND || trimmed.startsWith(HELP_PREFIX);
      if (!conversationId || !isHelp) {
        onSubmit(message);
        return;
      }

      const builtInLines = BUILT_IN_COMMANDS.map((cmd) => {
        // Preserve argument placeholders such as <name> as Markdown text.
        const description = cmd.skill.content?.replace(/[<>]/g, "\\$&") ?? "";
        return `- \`${cmd.command}\` — ${description}`;
      });
      const skillCommands = getSkillSlashCommands(
        isLoading ? undefined : skills,
      )
        .map((item) => item.command)
        .sort();
      const skillLines =
        skillCommands.length > 0
          ? skillCommands.map((command) => `- \`${command}\``)
          : ["- _No skill commands loaded_"];

      addInfo(
        conversationId,
        HELP_COMMAND,
        [
          "### Built-in commands",
          ...builtInLines,
          "",
          "### Skill commands",
          ...skillLines,
          "",
          "Type `/` to show the autocomplete menu.",
        ].join("\n"),
      );
    },
    [conversationId, onSubmit, skills, isLoading, addInfo],
  );
};
