/* Sign-in gate. Exposes window.FS: ready (resolves with the user), user, api(). */
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  let resolveReady;
  const FS = (window.FS = { user: null, ready: new Promise((r) => (resolveReady = r)) });

  // JSON call to the API. A 401 after sign-in means the session ended: start again from the gate.
  FS.api = async (path, method = "GET", body) => {
    const res = await fetch(path, {
      method,
      headers: body === undefined ? {} : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    const data = res.status === 204 ? null : await res.json().catch(() => ({}));
    if (res.status === 401 && FS.user) location.reload();
    if (!res.ok) throw new Error(typeof data?.detail === "string" ? data.detail : `HTTP ${res.status}`);
    return data;
  };

  function enter(user) {
    FS.user = user;
    $("gate").classList.add("hidden");
    $("user-name").textContent = `${user.username} · ${user.role}`;
    resolveReady(user);
  }

  $("login-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    $("login-error").textContent = "";
    try {
      enter(await FS.api("/api/auth/login", "POST", { username: $("login-user").value, password: $("login-pass").value }));
    } catch (err) {
      $("login-error").textContent = err.message;
    } finally {
      $("login-pass").value = "";
    }
  });

  $("btn-logout").addEventListener("click", async () => {
    try { await FS.api("/api/auth/logout", "POST"); } finally { location.reload(); }
  });

  FS.api("/api/auth/me").then(enter).catch(() => {
    $("gate").classList.remove("hidden");
    $("login-user").focus();
  });
})();
