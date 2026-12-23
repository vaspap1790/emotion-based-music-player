() => {
  const pause = (milliseconds) => new Promise((resolve) => setTimeout(resolve, milliseconds));
  const serverIsGone = async () => {
    for (let attempt = 0; attempt < 60; attempt += 1) {
      await pause(250);
      try {
        await fetch(window.location.origin, { method: "HEAD", cache: "no-store" });
      } catch {
        return true;
      }
    }
    return false;
  };
  // Not awaited: the click has to reach the server first.
  serverIsGone().then((gone) => {
    if (!gone) return;
    document.open();
    document.write(STOPPED_PAGE.replace("PORT", window.location.port));
    document.close();
  });
}
