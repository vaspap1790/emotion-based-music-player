// Swap the record sleeve for the YouTube player and back. YouTube is contacted only after "Play".
document.addEventListener("click", (event) => {
  const button = event.target.closest?.("[data-player]");
  const sleeve = button?.closest(".sleeve");
  if (!sleeve) return;

  if (button.dataset.player === "open") {
    sleeve.append(sleeve.querySelector("template").content.cloneNode(true));
    sleeve.classList.add("is-playing");
    sleeve.querySelector("[data-player=close]").focus();
  } else {
    // Removing the frame also stops the music.
    sleeve.querySelector(".player").remove();
    sleeve.classList.remove("is-playing");
    sleeve.querySelector("[data-player=open]").focus();
  }
});
