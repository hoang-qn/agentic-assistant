const title = document.querySelector("#reset-title");
const intro = document.querySelector("#reset-intro");
const emailLabel = document.querySelector("#reset-email");
const form = document.querySelector("#reset-form");
const password = document.querySelector("#new-password");
const confirmation = document.querySelector("#confirm-password");
const status = document.querySelector("#reset-status");
const errorMessage = document.querySelector("#reset-error");
const complete = document.querySelector("#reset-complete");
const completeMessage = document.querySelector("#reset-status-done");
const submit = document.querySelector("#reset-submit");

function showError(message) {
  form.hidden = true;
  emailLabel.hidden = true;
  errorMessage.textContent = message;
  errorMessage.hidden = false;
  document.querySelector("#reset-back").hidden = false;
}

function firebaseErrorMessage(error) {
  if (["auth/expired-action-code", "auth/invalid-action-code"].includes(error.code)) {
    return "Liên kết đặt lại mật khẩu không hợp lệ hoặc đã hết hạn. Hãy yêu cầu gửi liên kết mới.";
  }
  if (error.code === "auth/user-disabled" || error.code === "auth/user-not-found") {
    return "Tài khoản này không còn khả dụng.";
  }
  return "Không thể đặt lại mật khẩu lúc này. Hãy thử lại hoặc yêu cầu gửi liên kết mới.";
}

const params = new URLSearchParams(window.location.search);
const actionCode = params.get("oobCode");
if (params.get("mode") !== "resetPassword" || !actionCode) {
  showError("Liên kết đặt lại mật khẩu bị thiếu thông tin hoặc không đúng định dạng.");
} else {
  try {
    const configResponse = await fetch("/api/config", { cache: "no-store" });
    if (!configResponse.ok) throw new Error("config-unavailable");
    const config = await configResponse.json();
    if (!config.auth_enabled || !config.firebase_config) throw new Error("auth-unavailable");

    const [{ initializeApp }, { getAuth, verifyPasswordResetCode, confirmPasswordReset }] =
      await Promise.all([
        import("https://www.gstatic.com/firebasejs/11.6.0/firebase-app.js"),
        import("https://www.gstatic.com/firebasejs/11.6.0/firebase-auth.js"),
      ]);
    const auth = getAuth(initializeApp(config.firebase_config));
    const email = await verifyPasswordResetCode(auth, actionCode);
    emailLabel.textContent = `Đặt lại mật khẩu cho ${email}`;
    emailLabel.hidden = false;
    form.hidden = false;

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      status.textContent = "";
      status.classList.remove("is-error");
      if (password.value.length < 6) {
        status.textContent = "Mật khẩu cần có ít nhất 6 ký tự.";
        status.classList.add("is-error");
        password.focus();
        return;
      }
      if (password.value !== confirmation.value) {
        status.textContent = "Mật khẩu xác nhận không khớp.";
        status.classList.add("is-error");
        confirmation.focus();
        return;
      }

      submit.disabled = true;
      submit.textContent = "Đang cập nhật…";
      try {
        await confirmPasswordReset(auth, actionCode, password.value);
        form.hidden = true;
        emailLabel.hidden = true;
        title.textContent = "Đã đổi mật khẩu";
        intro.textContent = "Mật khẩu của bạn đã được cập nhật. Hãy đăng nhập bằng mật khẩu mới.";
        completeMessage.textContent = "Bạn có thể quay lại ứng dụng để đăng nhập.";
        complete.hidden = false;
      } catch (error) {
        status.textContent = firebaseErrorMessage(error);
        status.classList.add("is-error");
      } finally {
        submit.disabled = false;
        submit.textContent = "Lưu mật khẩu mới";
      }
    });
  } catch (error) {
    showError(error.code ? firebaseErrorMessage(error) : "Không thể khởi tạo xác thực. Hãy thử lại sau.");
  }
}
