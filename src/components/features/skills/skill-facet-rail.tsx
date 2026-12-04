import type { SkillCategoryId } from "@openhands/extensions/skills";
import type { LucideIcon } from "lucide-react";
import { useTranslation } from "react-i18next";
import type { I18nKey } from "#/i18n/declaration";
import { cn } from "#/utils/utils";
import { SKILL_CATEGORY_ICONS } from "#/utils/skill-category";
import { SkillFacetRow, type SkillFacetRowLabel } from "./skill-facet-row";

export type FacetRailRow = SkillFacetRowLabel & {
  value: string;
  count: number;
  checked: boolean;
  disabled: boolean;
};

/** A facet group of the Skills page, or of another catalog filtered the same way. */
export interface FacetRailGroup<TGroupId extends string> {
  id: TGroupId;
  labelKey: I18nKey;
  rows: FacetRailRow[];
}

interface SkillFacetRailProps<TGroupId extends string> {
  groups: FacetRailGroup<TGroupId>[];
  onToggle: (groupId: TGroupId, value: string) => void;
  className?: string;
}

/** Only the skill category group carries an icon; the rest are plain rows. */
function iconFor(groupId: string, value: string): LucideIcon | undefined {
  if (groupId !== "category") return undefined;
  return SKILL_CATEGORY_ICONS[value as SkillCategoryId];
}

export function SkillFacetRail<TGroupId extends string>({
  groups,
  onToggle,
  className,
}: SkillFacetRailProps<TGroupId>) {
  const { t } = useTranslation("openhands");

  if (groups.length === 0) return null;

  return (
    <div
      data-testid="skill-facet-rail"
      className={cn("flex min-w-0 flex-col gap-5", className)}
    >
      {groups.map((group) => {
        const titleId = `skill-facet-group-${group.id}-title`;
        return (
          <div
            key={group.id}
            data-testid={`skill-facet-group-${group.id}`}
            role="group"
            aria-labelledby={titleId}
            className="flex flex-col gap-1.5"
          >
            <span
              id={titleId}
              className="px-1 text-2xs font-semibold uppercase tracking-wider text-tertiary-alt"
            >
              {t(group.labelKey)}
            </span>
            {group.rows.map((row) => (
              <SkillFacetRow
                key={row.value}
                testId={`skill-facet-${group.id}-${row.value}`}
                {...(row.labelKey
                  ? { labelKey: row.labelKey }
                  : { label: row.label })}
                count={row.count}
                checked={row.checked}
                disabled={row.disabled}
                icon={iconFor(group.id, row.value)}
                onToggle={() => onToggle(group.id, row.value)}
              />
            ))}
          </div>
        );
      })}
    </div>
  );
}
