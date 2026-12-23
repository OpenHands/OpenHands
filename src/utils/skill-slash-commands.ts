import type { SlashCommandItem } from "#/hooks/chat/use-slash-command";
import type { SkillInfo } from "#/types/settings";
import { BUILT_IN_COMMANDS } from "./constants";

export function getSkillSlashCommands(
  skills: SkillInfo[] = [],
): SlashCommandItem[] {
  const seen = new Set(BUILT_IN_COMMANDS.map((item) => item.command));
  const items: SlashCommandItem[] = [];

  for (const skill of skills) {
    const triggers = (skill.triggers ?? []).filter((trigger) =>
      trigger.startsWith("/"),
    );
    if (triggers.length === 0 && skill.type === "agentskills") {
      triggers.push(`/${skill.name}`);
    }

    for (const command of triggers) {
      if (seen.has(command)) continue;
      seen.add(command);
      items.push({ skill, command });
    }
  }

  return items;
}
