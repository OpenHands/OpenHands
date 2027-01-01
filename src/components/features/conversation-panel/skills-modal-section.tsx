import type { ReactNode } from "react";
import { Typography } from "#/ui/typography";

interface SkillsModalSectionProps {
  title: string;
  count: number;
  children: ReactNode;
}

export function SkillsModalSection({
  title,
  count,
  children,
}: SkillsModalSectionProps) {
  return (
    <section className="w-full">
      <div className="sticky top-0 z-10 border-b border-border bg-surface-raised px-3 py-2">
        <div className="flex items-center justify-between gap-2">
          <Typography.Text
            size="xs"
            weight="medium"
            tracking="label"
            className="text-tertiary-light"
          >
            {title}
          </Typography.Text>
          <span className="inline-flex shrink-0 items-center rounded-full px-2 py-0.5 text-2xs font-medium leading-4 border border-border bg-surface text-tertiary-light">
            {count}
          </span>
        </div>
      </div>
      <div className="divide-y divide-border">{children}</div>
    </section>
  );
}
