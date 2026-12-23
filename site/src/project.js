const menu = document.querySelector(".section-menu");
const summary = menu.querySelector("summary");

document.addEventListener("click", (event) => {
  if (menu.open && (!menu.contains(event.target) || event.target.closest("a"))) menu.open = false;
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && menu.open) {
    menu.open = false;
    summary.focus();
  }
});

// Videos load and play only when the visitor presses play. Pause them off screen.
const observer = new IntersectionObserver((entries) => {
  for (const { target: film, isIntersecting } of entries) {
    if (!isIntersecting && document.pictureInPictureElement !== film) film.pause();
  }
});
for (const film of document.querySelectorAll("video")) observer.observe(film);
