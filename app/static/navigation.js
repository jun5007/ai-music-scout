(() => {
  const header = document.querySelector("[data-site-header]");
  if (!header) return;

  const toggle = header.querySelector("[data-nav-toggle]");
  const panel = header.querySelector("[data-site-navigation]");
  const closeButton = header.querySelector("[data-nav-close]");
  const backdrop = header.querySelector("[data-nav-backdrop]");
  const developerMenu = header.querySelector("[data-developer-menu]");
  const mobileLayout = window.matchMedia("(max-width: 1180px)");
  let menuOpen = false;

  const focusableElements = () => Array.from(panel.querySelectorAll(
    "a[href], button:not([disabled]), summary, [tabindex]:not([tabindex='-1'])",
  )).filter((element) => (
    !element.hidden
    && element.getAttribute("aria-hidden") !== "true"
    && element.getClientRects().length > 0
  ));

  const setMenuState = (open, { restoreFocus = true } = {}) => {
    menuOpen = Boolean(open && mobileLayout.matches);
    document.body.classList.toggle("nav-open", menuOpen);
    panel.classList.toggle("open", menuOpen);
    toggle.setAttribute("aria-expanded", menuOpen ? "true" : "false");
    toggle.setAttribute("aria-label", menuOpen ? "전체 메뉴 닫기" : "전체 메뉴 열기");
    backdrop.hidden = !menuOpen;

    if (mobileLayout.matches) panel.setAttribute("aria-hidden", menuOpen ? "false" : "true");
    else panel.removeAttribute("aria-hidden");

    if (menuOpen) closeButton.focus();
    else if (restoreFocus && mobileLayout.matches) toggle.focus();
  };

  toggle.addEventListener("click", () => setMenuState(!menuOpen));
  closeButton.addEventListener("click", () => setMenuState(false));
  backdrop.addEventListener("click", () => setMenuState(false));

  panel.addEventListener("click", (event) => {
    if (event.target.closest("a[href]") && mobileLayout.matches) setMenuState(false, { restoreFocus: false });
  });

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      if (menuOpen) {
        event.preventDefault();
        setMenuState(false);
      } else if (developerMenu?.open) {
        developerMenu.open = false;
        developerMenu.querySelector("summary")?.focus();
      }
      return;
    }
    if (event.key !== "Tab" || !menuOpen) return;
    const focusable = focusableElements();
    if (!focusable.length) return;
    const first = focusable[0];
    const last = focusable[focusable.length - 1];
    if (event.shiftKey && document.activeElement === first) {
      event.preventDefault();
      last.focus();
    } else if (!event.shiftKey && document.activeElement === last) {
      event.preventDefault();
      first.focus();
    }
  });

  const syncLayout = () => setMenuState(false, { restoreFocus: false });
  mobileLayout.addEventListener("change", syncLayout);
  syncLayout();
})();
