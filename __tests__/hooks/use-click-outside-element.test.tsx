import React from "react";
import { flushSync } from "react-dom";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, test, vi } from "vitest";
import { useClickOutsideElement } from "#/hooks/use-click-outside-element";

interface ClickOutsideTestComponentProps {
  callback: () => void;
}

function ClickOutsideTestComponent({
  callback,
}: ClickOutsideTestComponentProps) {
  const ref = useClickOutsideElement<HTMLDivElement>(callback);

  return (
    <div>
      <div data-testid="inside-element" ref={ref} />
      <div data-testid="outside-element" />
    </div>
  );
}

test("call the callback when the element is clicked outside", async () => {
  const user = userEvent.setup();
  const callback = vi.fn();
  render(<ClickOutsideTestComponent callback={callback} />);

  const insideElement = screen.getByTestId("inside-element");
  const outsideElement = screen.getByTestId("outside-element");

  await user.click(insideElement);
  expect(callback).not.toHaveBeenCalled();

  await user.click(outsideElement);
  expect(callback).toHaveBeenCalled();
});

test("does not call the callback when clicking the ignored trigger", async () => {
  const user = userEvent.setup();
  const callback = vi.fn();

  function Harness() {
    const ignoreOutsideClickRef = React.useRef<HTMLButtonElement>(null);
    const ref = useClickOutsideElement<HTMLDivElement>(
      callback,
      ignoreOutsideClickRef,
    );

    return (
      <div>
        <div data-testid="inside-element" ref={ref} />
        <button
          ref={ignoreOutsideClickRef}
          type="button"
          data-testid="ignored-trigger"
        />
        <div data-testid="outside-element" />
      </div>
    );
  }

  render(<Harness />);

  await user.click(screen.getByTestId("ignored-trigger"));
  expect(callback).not.toHaveBeenCalled();

  await user.click(screen.getByTestId("outside-element"));
  expect(callback).toHaveBeenCalledTimes(1);
});

test("does not call the callback when the clicked inside element unmounts during the click", async () => {
  // A menu option that closes its own menu is removed from the DOM by the
  // time the document listener runs; it was still inside when clicked.
  const user = userEvent.setup();
  const callback = vi.fn();

  function Harness() {
    const ref = useClickOutsideElement<HTMLDivElement>(callback);
    const [optionVisible, setOptionVisible] = React.useState(true);

    return (
      <div ref={ref}>
        {optionVisible ? (
          <button
            type="button"
            data-testid="self-closing-option"
            onClick={() => flushSync(() => setOptionVisible(false))}
          />
        ) : null}
      </div>
    );
  }

  render(<Harness />);

  await user.click(screen.getByTestId("self-closing-option"));

  expect(screen.queryByTestId("self-closing-option")).not.toBeInTheDocument();
  expect(callback).not.toHaveBeenCalled();
});

test("does not attach a document click listener or invoke callback while disabled", async () => {
  const user = userEvent.setup();
  const callback = vi.fn();
  const addSpy = vi.spyOn(document, "addEventListener");
  const removeSpy = vi.spyOn(document, "removeEventListener");

  function Harness({ enabled }: { enabled: boolean }) {
    const ref = useClickOutsideElement<HTMLDivElement>(
      callback,
      undefined,
      enabled,
    );
    return (
      <div>
        <div data-testid="inside" ref={ref} />
        <div data-testid="outside" />
      </div>
    );
  }

  const { rerender } = render(<Harness enabled={false} />);
  expect(
    addSpy.mock.calls.filter(([eventName]) => eventName === "click"),
  ).toHaveLength(0);

  await user.click(screen.getByTestId("outside"));
  expect(callback).not.toHaveBeenCalled();

  rerender(<Harness enabled />);
  expect(
    addSpy.mock.calls.filter(([eventName]) => eventName === "click"),
  ).toHaveLength(1);

  await user.click(screen.getByTestId("outside"));
  expect(callback).toHaveBeenCalledTimes(1);

  rerender(<Harness enabled={false} />);
  expect(
    removeSpy.mock.calls.filter(([eventName]) => eventName === "click"),
  ).toHaveLength(1);

  addSpy.mockRestore();
  removeSpy.mockRestore();
});
