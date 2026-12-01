const config = await fetch("/api/config").then((response) => response.json());
if (config.auth_enabled && config.firebase_config) {
  const { initializeApp } = await import("https://www.gstatic.com/firebasejs/11.6.0/firebase-app.js");
  const {
    getAuth, setPersistence, browserSessionPersistence, signInWithEmailAndPassword,
    createUserWithEmailAndPassword, sendEmailVerification, sendPasswordResetEmail,
    GoogleAuthProvider, signInWithPopup, signInWithRedirect, getRedirectResult, signOut,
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
  let register = false;

  function showAuthError(error) {
    const messages = {
      "auth/email-already-in-use": "Email này đã được đăng ký. Hãy đăng nhập hoặc dùng email khác.",
      "auth/weak-password": "Mật khẩu chưa đủ mạnh. Hãy chọn mật khẩu dài hơn.",
      "auth/invalid-email": "Địa chỉ email chưa đúng định dạng.",
      "auth/invalid-credential": "Email hoặc mật khẩu không đúng.",
      "auth/too-many-requests": "Bạn thử quá nhiều lần. Hãy chờ một chút rồi thử lại.",
      "auth/popup-closed-by-user": "Cửa sổ đăng nhập Google đã bị đóng.",
      "auth/popup-blocked": "Trình duyệt đã chặn cửa sổ đăng nhập. Hãy cho phép popup rồi thử lại.",
    };
    status.textContent = messages[error.code] || error.message || "Không thể hoàn tất yêu cầu. Hãy thử lại.";
  }

  function setMode(isRegister) {
    register = isRegister;
    document.querySelector("#account-title").textContent = register ? "Tạo tài khoản" : "Đăng nhập";
    document.querySelector("#account-intro").textContent = register
      ? "Tạo tài khoản để lưu các cuộc trò chuyện và tài liệu của bạn."
      : "Đăng nhập để tiếp tục với các cuộc trò chuyện và tài liệu đã lưu.";
    submitButton.textContent = register ? "Tạo tài khoản" : "Đăng nhập";
    modeButton.textContent = register ? "Đã có tài khoản? Đăng nhập" : "Tạo tài khoản";
    resetButton.hidden = register;
    password.autocomplete = register ? "new-password" : "current-password";
    status.textContent = "";
  }

  async function establishSession(user) {
    if (!user.emailVerified) {
      await sendEmailVerification(user);
      status.textContent = "Đã gửi email xác minh. Hãy xác minh rồi đăng nhập lại.";
      await signOut(auth);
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
  document.querySelector("#account-close").addEventListener("click", () => dialog.close());
  modeButton.addEventListener("click", () => {
    setMode(!register);
  });
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    status.textContent = "Đang xử lý…";
    submitButton.disabled = true;
    googleButton.disabled = true;
    try {
      if (register) {
        const result = await createUserWithEmailAndPassword(auth, email.value, password.value);
        await sendEmailVerification(result.user);
        await signOut(auth);
        status.textContent = "Đã gửi email xác minh. Hãy xác minh rồi đăng nhập.";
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
  document.querySelector("#account-reset").addEventListener("click", async () => {
    if (!email.value) { status.textContent = "Nhập email trước khi đặt lại mật khẩu."; return; }
    try {
      await sendPasswordResetEmail(auth, email.value);
      status.textContent = "Nếu email có tài khoản, bạn sẽ nhận được hướng dẫn đặt lại mật khẩu.";
    } catch (_) {
      status.textContent = "Không gửi được yêu cầu. Hãy thử lại sau.";
    }
  });
  document.querySelector("#account-google").addEventListener("click", async () => {
    status.textContent = "Đang mở đăng nhập Google…";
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
      status.textContent = "Không thể đăng xuất. Hãy thử lại.";
    }
  });
  try {
    const redirect = await getRedirectResult(auth);
    if (redirect) await establishSession(redirect.user);
  } catch (error) {
    dialog.showModal();
    status.textContent = error.message || "Không thể hoàn tất đăng nhập Google.";
  }
}
