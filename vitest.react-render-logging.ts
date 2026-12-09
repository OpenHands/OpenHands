// React's development build logs every committed render to the browser's
// performance track, diffing each component's old and new props as it does.
// It only does so when `console.timeStamp` exists at the moment react-dom
// loads, and jsdom's console has none. `vitest.setup.ts` imports this first,
// ahead of React, so tests run the same render path as the dev server and a
// prop that throws when read fails the test instead of freezing the app.
if (typeof console.timeStamp !== "function") {
  console.timeStamp = () => {};
}
