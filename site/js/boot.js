// Runs before first paint: mark JS as available and apply the saved theme so the page
// never flashes the wrong colours.
(function () {
  var root = document.documentElement;
  root.classList.add('js');
  try {
    var saved = JSON.parse(localStorage.getItem('ierm.progress.v1') || '{}');
    var theme = saved && saved.settings && saved.settings.theme;
    if (theme === 'light' || theme === 'dark') root.setAttribute('data-theme', theme);
  } catch (e) { /* storage unavailable: follow the system theme */ }
})();
