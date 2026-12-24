import { useMemo } from "react";
import { useTranslation } from "react-i18next";
import { TaskItem as TaskItemType } from "#/types/agent-server/core/base/common";
import CircleIcon from "#/icons/u-circle.svg?react";
import CheckCircleIcon from "#/icons/u-check-circle.svg?react";
import CheckCircleHalfIcon from "#/icons/u-check-circle-half.svg?react";
import { cn } from "#/utils/utils";
import { Typography } from "#/ui/typography";
import { I18nKey } from "#/i18n/declaration";

interface TaskItemProps {
  task: TaskItemType;
}

export function TaskItem({ task }: TaskItemProps) {
  const { t } = useTranslation("openhands");

  const icon = useMemo(() => {
    switch (task.status) {
      case "todo":
        return <CircleIcon className="w-4 h-4 text-contrast" />;
      case "in_progress":
        return <CheckCircleHalfIcon className="w-4 h-4 text-contrast" />;
      case "done":
        return <CheckCircleIcon className="w-4 h-4 text-muted" />;
      default:
        return <CircleIcon className="w-4 h-4 text-contrast" />;
    }
  }, [task.status]);

  const isDoneStatus = task.status === "done";

  return (
    <div
      className="flex gap-3.5 items-center px-4 py-2 w-full"
      data-name="item"
    >
      <div className="shrink-0">{icon}</div>
      <div className="flex flex-col items-start justify-center leading-5 text-nowrap whitespace-pre font-normal">
        <Typography.Text
          size="xs"
          className={cn("text-contrast", isDoneStatus && "text-muted")}
        >
          {task.title}
        </Typography.Text>
        {task.notes && (
          <Typography.Text size="3xs" className="text-muted">
            {t(I18nKey.TASK_TRACKING_OBSERVATION$TASK_NOTES)}: {task.notes}
          </Typography.Text>
        )}
      </div>
    </div>
  );
}
