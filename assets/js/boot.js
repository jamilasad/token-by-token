/* Runs in <head>, before first paint: sets the theme and starts collecting script errors
   (tools/check_pages.py reads them back in self-test mode). */
(function () {
  'use strict';
  var errs = window.__tbtErrors = [];
  window.addEventListener('error', function (e) {
    if (e && e.message) errs.push(e.message + (e.filename ? ' @ ' + String(e.filename).split('/').pop() + ':' + e.lineno : ''));
  });
  window.addEventListener('unhandledrejection', function (e) { errs.push('promise: ' + (e.reason && e.reason.message ? e.reason.message : e.reason)); });
  var t = 'system';
  try { t = localStorage.getItem('tbt.theme') || 'system'; } catch (e) {}
  var dark = t === 'dark' || (t === 'system' && window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches);
  document.documentElement.dataset.theme = dark ? 'dark' : 'light';
  document.documentElement.dataset.themePref = t;
  /* the reader's page width: narrow, medium (the default) or wide */
  var pw = 'medium';
  try { pw = localStorage.getItem('tbt.width') || 'medium'; } catch (e) {}
  document.documentElement.dataset.width = pw === 'narrow' || pw === 'wide' ? pw : 'medium';
  var me = document.currentScript && document.currentScript.src;
  if (me) { var ico = document.createElement('link'); ico.rel = 'icon'; ico.type = 'image/svg+xml'; ico.href = me.replace(/js\/boot\.js.*$/, 'favicon.svg'); document.head.appendChild(ico); }
})();
