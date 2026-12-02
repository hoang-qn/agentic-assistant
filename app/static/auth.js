const config = await fetch("/api/config").then((response) => response.json());
if (config.auth_enabled && config.firebase_config) {
  const { initializeApp } = await import("https://www.gstatic.com/firebasejs/11.6.0/firebase-app.js");
  const {
    getAuth, setPersistence, browserSessionPersistence, signInWithEmailAndPassword, reload,
    createUserWithEmailAndPassword, sendEmailVerification, sendPasswordResetEmail,
    GoogleAuthProvider, signInWithPopup, signInWithRedirect, getRedirectResult, signOut, deleteUser,
  } = await import("https://www.gstatic.com/firebasejs/11.6.0/firebase-auth.js");

  const auth = getAuth(initializeApp(config.firebase_config));
  await setPersistence(auth, browserSessionPersistence);
  const dialog = document.querySelector("#account-dialog");
  const status = document.querySelector("#account-status");
  const form = document.querySelector("#account-form");
  const email = document.querySelector("#account-email");
  const password = document.querySelector("#account-password");
  const modeButton = document.querySelector("#account-mode");
  const resetButton = document.querySelector("#account-reset");
  const submitButton = document.querySelector("#account-submit");
  const googleButton = document.querySelector("#account-google");
  const verificationPanel = document.querySelector("#account-verification");
  const verificationEmail = document.querySelector("#account-verification-email");
  const verificationStatus = document.querySelector("#account-verification-status");
  const emailLabel = email.closest("label");
  const passwordLabel = password.closest("label");
  const deletePanel = document.querySelector("#account-delete-panel");
  const deleteWord = document.querySelector("#account-delete-word");
  const deletePassword = document.querySelector("#account-delete-password");
  const deleteConfirm = document.querySelector("#account-delete-confirm");
  const deleteStatus = document.querySelector("#account-delete-status");
  let register = false;
  let reauthenticatedDeleteUser = null;
  let firebaseAccountDeleted = false;
  let verificationPoll = null;
  let verificationCheckInFlight = false;

  function setAccountStatus(message, { error = false } = {}) {
    status.textContent = message;
    status.classList.toggle("is-error", error);
    status.hidden = !message;
  }

  async function checkEmailVerification(user, announcePending = true) {
    if (!user || verificationCheckInFlight) return;
    verificationCheckInFlight = true;
    try {
      await reload(user);
      if (user.emailVerified) {
        if (verificationPoll) clearInterval(verificationPoll);
        verificationPoll = null;
        verificationStatus.textContent = "Đã xác minh. Đang đăng nhập…";
        await establishSession(user);
      } else if (announcePending) {
        verificationStatus.textContent = "Chưa thấy xác nhận. Hãy mở liên kết trong email rồi thử lại.";
      }
    } catch (error) {
      if (announcePending) verificationStatus.textContent = error.message || "Không kiểm tra được. Hãy thử lại.";
    } finally {
      verificationCheckInFlight = false;
    }
  }

  function startVerificationPolling(user) {
    if (verificationPoll) clearInterval(verificationPoll);
    verificationPoll = setInterval(() => {
      if (!verificationPanel.hidden && document.visibilityState === "visible") {
        void checkEmailVerification(user, false);
      }
    }, 4000);
  }

  function showVerification(user, message = "") {
    register = false;
    document.querySelector("#account-title").textContent = "Xác minh email";
    document.querySelector("#account-intro").textContent = "Chỉ còn một bước để hoàn tất đăng ký và lưu các cuộc trò chuyện của bạn.";
    emailLabel.hidden = true;
    passwordLabel.hidden = true;
    submitButton.hidden = true;
    document.querySelector("#account-divider").hidden = true;
    googleButton.hidden = true;
    document.querySelector("#account-links").hidden = true;
    verificationPanel.hidden = false;
    verificationEmail.textContent = user.email || email.value;
    verificationStatus.textContent = message;
    setAccountStatus("");
    document.querySelector("#account-close").textContent = "Tiếp tục dùng thử";
    startVerificationPolling(user);
  }

  function showForm() {
    if (verificationPoll) clearInterval(verificationPoll);
    verificationPoll = null;
    emailLabel.hidden = false;
    passwordLabel.hidden = false;
    submitButton.hidden = false;
    document.querySelector("#account-divider").hidden = false;
    googleButton.hidden = false;
    document.querySelector("#account-links").hidden = false;
    verificationPanel.hidden = true;
  }

  function showAuthError(error) {
    const messages = {
      "auth/email-already-in-use": "Email này đã được đăng ký. Hãy đăng nhập hoặc dùng email khác.",
      "auth/weak-password": "Mật khẩu chưa đủ mạnh. Hãy chọn mật khẩu dài hơn.",
      "auth/invalid-email": "Địa chỉ email chưa đúng định dạng.",
      "auth/invalid-credential": "Email hoặc mật khẩu không đúng.",
      "auth/wrong-password": "Email hoặc mật khẩu không đúng.",
      "auth/user-not-found": "Không tìm thấy tài khoản với email này.",
      "auth/too-many-requests": "Bạn thử quá nhiều lần. Hãy chờ một chút rồi thử lại.",
      "auth/popup-closed-by-user": "Cửa sổ đăng nhập Google đã bị đóng.",
      "auth/popup-blocked": "Trình duyệt đã chặn cửa sổ đăng nhập. Hãy cho phép popup rồi thử lại.",
    };
    setAccountStatus(
      messages[error.code] || error.message || "Không thể hoàn tất yêu cầu. Hãy thử lại.",
      { error: true },
    );
  }

  function setMode(isRegister) {
    register = isRegister;
    showForm();
    document.querySelector("#account-title").textContent = register ? "Tạo tài khoản" : "Đăng nhập";
    document.querySelector("#account-intro").textContent = register
      ? "Tạo tài khoản để lưu các cuộc trò chuyện và tài liệu của bạn."
      : "Đăng nhập để tiếp tục với các cuộc trò chuyện và tài liệu đã lưu.";
    submitButton.textContent = register ? "Tạo tài khoản" : "Đăng nhập";
    modeButton.textContent = register ? "Đã có tài khoản? Đăng nhập" : "Tạo tài khoản";
    resetButton.hidden = register;
    password.autocomplete = register ? "new-password" : "current-password";
    setAccountStatus("");
  }

  async function establishSession(user) {
    if (!user.emailVerified) {
      showVerification(user, "Email này chưa được xác minh. Hãy mở email để xác minh trước khi tiếp tục.");
      return;
    }
    const response = await fetch("/api/auth/session", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id_token: await user.getIdToken(true) }),
    });
    if (!response.ok) {
      const data = await response.json();
      throw new Error(data.detail || "Không tạo được phiên đăng nhập.");
    }
    await signOut(auth);
    location.reload();
  }

  document.querySelector("#account-button").addEventListener("click", () => dialog.showModal());
  document.querySelector("#account-dialog-dismiss").addEventListener("click", () => dialog.close());
  document.querySelector("#account-close").addEventListener("click", () => dialog.close());
  modeButton.addEventListener("click", () => {
    setMode(!register);
  });
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    setAccountStatus("Đang xử lý…");
    submitButton.disabled = true;
    googleButton.disabled = true;
    try {
      if (register) {
        const result = await createUserWithEmailAndPassword(auth, email.value, password.value);
        await sendEmailVerification(result.user);
        showVerification(result.user);
      } else {
        const result = await signInWithEmailAndPassword(auth, email.value, password.value);
        await establishSession(result.user);
      }
    } catch (error) {
      showAuthError(error);
    } finally {
      submitButton.disabled = false;
      googleButton.disabled = false;
    }
  });
  document.querySelector("#account-verified").addEventListener("click", async () => {
    const user = auth.currentUser;
    if (!user) {
      setMode(false);
      setAccountStatus("Hãy đăng nhập lại sau khi xác minh email.", { error: true });
      return;
    }
    verificationStatus.textContent = "Đang kiểm tra trạng thái xác minh…";
    await checkEmailVerification(user);
  });
  document.querySelector("#account-resend-verification").addEventListener("click", async (event) => {
    const user = auth.currentUser;
    if (!user) {
      verificationStatus.textContent = "Phiên đăng ký đã hết. Hãy quay lại đăng nhập để tiếp tục.";
      return;
    }
    const button = event.currentTarget;
    button.disabled = true;
    try {
      await sendEmailVerification(user);
      verificationStatus.textContent = "Đã gửi lại email xác minh. Hãy kiểm tra hộp thư và thư mục spam.";
    } catch (error) {
      verificationStatus.textContent = error.code === "auth/too-many-requests"
        ? "Bạn vừa gửi email gần đây. Hãy chờ một chút rồi thử lại."
        : "Không gửi lại được email. Hãy thử lại sau.";
    } finally {
      button.disabled = false;
    }
  });
  document.querySelector("#account-back-to-login").addEventListener("click", async () => {
    if (verificationPoll) clearInterval(verificationPoll);
    verificationPoll = null;
    await signOut(auth);
    emailLabel.hidden = false;
    passwordLabel.hidden = false;
    setMode(false);
  });
  document.querySelector("#account-reset").addEventListener("click", async () => {
    if (!email.value) { setAccountStatus("Nhập email trước khi đặt lại mật khẩu.", { error: true }); return; }
    try {
      await sendPasswordResetEmail(auth, email.value);
      setAccountStatus("Nếu email có tài khoản, bạn sẽ nhận được hướng dẫn đặt lại mật khẩu.");
    } catch (_) {
      setAccountStatus("Không gửi được yêu cầu. Hãy thử lại sau.", { error: true });
    }
  });
  document.querySelector("#account-google").addEventListener("click", async () => {
    setAccountStatus("Đang mở đăng nhập Google…");
    googleButton.disabled = true;
    submitButton.disabled = true;
    try {
      const provider = new GoogleAuthProvider();
      if (matchMedia("(max-width: 720px)").matches) {
        await signInWithRedirect(auth, provider);
      } else {
        await establishSession((await signInWithPopup(auth, provider)).user);
      }
    } catch (error) {
      showAuthError(error);
    } finally {
      googleButton.disabled = false;
      submitButton.disabled = false;
    }
  });
  document.querySelector("#account-logout").addEventListener("click", async () => {
    const response = await fetch("/api/auth/session", { method: "DELETE" });
    if (response.ok) location.reload();
    else {
      status.hidden = false;
      setAccountStatus("Không thể đăng xuất. Hãy thử lại.", { error: true });
    }
  });
  document.querySelector("#account-delete-open").addEventListener("click", () => {
    deletePanel.hidden = false;
    deleteWord.value = "";
    deletePassword.value = "";
    deleteStatus.textContent = "";
    reauthenticatedDeleteUser = null;
    deleteConfirm.disabled = true;
    deleteWord.focus();
  });
  deleteWord.addEventListener("input", () => {
    deleteConfirm.disabled = deleteWord.value !== "delete"
      || (!deletePassword.value && !reauthenticatedDeleteUser);
  });
  deletePassword.addEventListener("input", () => {
    reauthenticatedDeleteUser = null;
    deleteConfirm.disabled = deleteWord.value !== "delete"
      || (!deletePassword.value && !reauthenticatedDeleteUser);
  });
  document.querySelector("#account-delete-google").addEventListener("click", async (event) => {
    const button = event.currentTarget;
    button.disabled = true;
    deleteStatus.textContent = "Đang xác minh bằng Google…";
    try {
      const profile = await fetch("/api/auth/me").then((response) => response.json());
      if (!profile.uid) throw new Error("Không xác định được tài khoản đang đăng nhập.");
      const result = await signInWithPopup(auth, new GoogleAuthProvider());
      if (result.user.uid !== profile.uid) {
        await signOut(auth);
        throw new Error("Tài khoản Google không khớp với tài khoản đang đăng nhập.");
      }
      reauthenticatedDeleteUser = result.user;
      deletePassword.value = "";
      deleteStatus.textContent = "Đã xác minh danh tính. Nhập delete để bật nút xóa.";
      deleteConfirm.disabled = deleteWord.value !== "delete";
    } catch (error) {
      deleteStatus.textContent = error.code === "auth/popup-closed-by-user"
        ? "Cửa sổ xác minh đã đóng. Bạn có thể thử lại."
        : error.message || "Không xác minh được bằng Google.";
    } finally {
      button.disabled = false;
    }
  });
  document.querySelector("#account-delete-cancel").addEventListener("click", () => {
    deletePanel.hidden = true;
    deleteStatus.textContent = "";
    reauthenticatedDeleteUser = null;
  });
  deleteConfirm.addEventListener("click", async () => {
    if (deleteWord.value !== "delete") return;
    deleteConfirm.disabled = true;
    deleteStatus.textContent = "Đang xóa tài khoản và dữ liệu…";
    try {
      if (firebaseAccountDeleted) {
        const cleanupResponse = await fetch("/api/auth/account", { method: "DELETE" });
        if (!cleanupResponse.ok && cleanupResponse.status !== 401) {
          throw new Error("Chưa dọn được phiên và dữ liệu demo. Hãy thử lại.");
        }
        location.reload();
        return;
      }
      const profile = await fetch("/api/auth/me").then((response) => response.json());
      if (!profile.uid || !profile.email) throw new Error("Phiên đăng nhập không hợp lệ.");
      let user = reauthenticatedDeleteUser;
      if (deletePassword.value) {
        user = (await signInWithEmailAndPassword(auth, profile.email, deletePassword.value)).user;
      }
      if (!user || user.uid !== profile.uid) {
        throw new Error("Hãy xác minh lại bằng mật khẩu hoặc đúng tài khoản Google trước khi xóa.");
      }
      await deleteUser(user);
      firebaseAccountDeleted = true;
      const response = await fetch("/api/auth/account", { method: "DELETE" });
      if (!response.ok) {
        let detail = "";
        try { detail = (await response.json()).detail || ""; } catch (_) {}
        throw new Error(detail || "Tài khoản đã bị xóa nhưng chưa dọn được phiên và dữ liệu demo. Hãy tải lại trang rồi thử lại.");
      }
      await signOut(auth).catch(() => {});
      location.reload();
    } catch (error) {
      deleteStatus.textContent = firebaseAccountDeleted
        ? (error.message || "Tài khoản đã bị xóa. Chưa dọn được phiên và dữ liệu demo; vui lòng tải lại trang hoặc liên hệ quản trị viên.")
        : error.code === "auth/requires-recent-login"
          ? "Phiên xác minh đã hết hạn. Hãy xác minh lại rồi thử xóa."
          : error.code === "auth/wrong-password" || error.code === "auth/invalid-credential"
            ? "Mật khẩu không đúng. Hãy thử lại."
            : error.message || "Không xóa được tài khoản. Hãy thử lại.";
      deleteConfirm.disabled = deleteWord.value !== "delete"
        || (!deletePassword.value && !reauthenticatedDeleteUser);
    }
  });
  try {
    const redirect = await getRedirectResult(auth);
    if (redirect) await establishSession(redirect.user);
  } catch (error) {
    dialog.showModal();
    setAccountStatus(error.message || "Không thể hoàn tất đăng nhập Google.", { error: true });
  }
}
