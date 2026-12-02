const notice = document.querySelector("#notice");
let dashboard = null;

function readCookie(name) {
  const prefix = `${name}=`;
  const entry = document.cookie.split("; ").find((item) => item.startsWith(prefix));
  return entry ? decodeURIComponent(entry.slice(prefix.length)) : "";
}

async function api(path, options = {}) {
  const headers = new Headers(options.headers || {});
  if (options.body) headers.set("Content-Type", "application/json");
  if (options.method && options.method !== "GET") {
    headers.set("X-Agentic-CSRF", readCookie("agentic_csrf"));
  }
  const response = await fetch(path, { ...options, headers });
  if (!response.ok) {
    let message = `Yêu cầu thất bại (${response.status}).`;
    try { message = (await response.json()).detail || message; } catch (_) {}
    throw new Error(message);
  }
  return response.status === 204 ? null : response.json();
}

function showNotice(message, isError = false) {
  notice.textContent = message;
  notice.classList.add("visible");
  notice.style.borderColor = isError ? "#f0d1ce" : "#cde4d8";
  notice.style.color = isError ? "#9e332d" : "#225f4e";
  notice.style.background = isError ? "#fff6f5" : "#f1faf5";
  window.setTimeout(() => notice.classList.remove("visible"), 5500);
}

function node(tag, text, className) {
  const element = document.createElement(tag);
  if (text !== undefined && text !== null) element.textContent = String(text);
  if (className) element.className = className;
  return element;
}

function actionButton(label, action, ownerId, extra = {}) {
  const button = node("button", label, `button small ${extra.danger ? "danger" : ""}`);
  button.type = "button";
  button.dataset.action = action;
  button.dataset.ownerId = ownerId;
  if (extra.uid) button.dataset.uid = extra.uid;
  if (extra.reset) button.dataset.reset = extra.reset;
  return button;
}

function renderSettings(settings) {
  const form = document.querySelector("#settings-form");
  for (const [key, value] of Object.entries(settings)) {
    const input = form.elements.namedItem(key);
    if (input) input.value = value;
  }
}

function renderUsers(users, settings) {
  const body = document.querySelector("#users-body");
  body.replaceChildren();
  if (!users.length) {
    body.append(node("tr")).append(node("td", "Chưa có tài khoản nào đăng nhập.", "empty"));
    body.lastElementChild.firstElementChild.colSpan = 6;
    return;
  }
  for (const user of users) {
    const row = node("tr");
    const account = node("td", undefined, "account");
    account.append(node("strong", user.email || "(không có email)"));
    account.append(node("span", user.uid, "uid"));
    row.append(account, node("td", user.role === "owner" ? "Chủ dự án" : "Người dùng"));
    row.append(node("td", `${user.chats_used} / ${user.chat_override ?? settings.user_daily_chats}`));
    row.append(node("td", `${user.conversations_used} / ${user.conversation_override ?? settings.user_daily_conversations}`));

    const overrideCell = node("td");
    if (user.role === "owner") {
      overrideCell.append(node("span", "—", "muted"));
    } else {
      const inputs = node("div", undefined, "row-actions");
      const chats = node("input");
      chats.className = "override-input";
      chats.type = "number";
      chats.min = "1";
      chats.max = "1000";
      chats.placeholder = String(settings.user_daily_chats);
      chats.value = user.chat_override ?? "";
      chats.setAttribute("aria-label", `Quota chat riêng cho ${user.email}`);
      const conversations = node("input");
      conversations.className = "override-input";
      conversations.type = "number";
      conversations.min = "1";
      conversations.max = "1000";
      conversations.placeholder = String(settings.user_daily_conversations);
      conversations.value = user.conversation_override ?? "";
      conversations.setAttribute("aria-label", `Quota hội thoại riêng cho ${user.email}`);
      inputs.append(chats, conversations);
      overrideCell.append(inputs);
    }
    row.append(overrideCell);

    const actions = node("td", undefined, "actions");
    const buttons = node("div", undefined, "row-actions");
    if (user.role !== "owner") {
      buttons.append(
        actionButton("Lưu quota", "save-user-quota", `user:${user.uid}`, { uid: user.uid }),
        actionButton("Mặc định", "clear-user-quota", `user:${user.uid}`, { uid: user.uid }),
        actionButton("Reset chat", "reset-usage", `user:${user.uid}`, { reset: "chats" }),
        actionButton("Reset hội thoại", "reset-usage", `user:${user.uid}`, { reset: "conversations" }),
      );
    } else {
      buttons.append(node("span", "Quota owner không chỉnh tại đây.", "muted"));
    }
    actions.append(buttons);
    row.append(actions);
    ["Tài khoản", "Role", "Chat đã dùng", "Hội thoại mới", "Quota riêng/ngày", "Thao tác"]
      .forEach((label, index) => { row.children[index].dataset.label = label; });
    body.append(row);
  }
}

function renderGuests(guests, settings) {
  const body = document.querySelector("#guests-body");
  body.replaceChildren();
  if (!guests.length) {
    const row = node("tr");
    const cell = node("td", "Chưa ghi nhận lượt dùng thử hôm nay.", "empty");
    cell.colSpan = 5;
    row.append(cell);
    body.append(row);
    return;
  }
  for (const guest of guests) {
    const row = node("tr");
    const idCell = node("td", undefined, "account");
    idCell.append(node("strong", guest.label));
    idCell.append(node("span", "Mã ẩn danh theo cookie", "uid"));
    row.append(idCell);
    row.append(node("td", `${guest.chats_used} / ${settings.guest_daily_chats}`));
    row.append(node("td", `${guest.conversations_used} / ${settings.guest_daily_conversations}`));
    row.append(node("td", guest.last_seen_at ? new Date(guest.last_seen_at).toLocaleString("vi-VN") : "—"));
    const actions = node("td", undefined, "actions");
    const buttons = node("div", undefined, "row-actions");
    buttons.append(
      actionButton("Reset chat", "reset-usage", guest.owner_id, { reset: "chats" }),
      actionButton("Reset hội thoại", "reset-usage", guest.owner_id, { reset: "conversations" }),
    );
    actions.append(buttons);
    row.append(actions);
    ["Mã khách", "Chat đã dùng", "Hội thoại mới", "Hội thoại gần nhất", "Thao tác"]
      .forEach((label, index) => { row.children[index].dataset.label = label; });
    body.append(row);
  }
}

function renderAudit(events) {
  const body = document.querySelector("#audit-body");
  body.replaceChildren();
  if (!events.length) {
    const row = node("tr");
    const cell = node("td", "Chưa có thao tác quản trị.", "empty");
    cell.colSpan = 4;
    row.append(cell);
    body.append(row);
    return;
  }
  for (const event of events) {
    const row = node("tr");
    row.append(node("td", new Date(event.created_at).toLocaleString("vi-VN")));
    row.append(node("td", event.action));
    row.append(node("td", event.target));
    const detailCell = node("td");
    const details = node("details");
    details.append(node("summary", "Xem chi tiết"));
    details.append(node("pre", event.details));
    detailCell.append(details);
    row.append(detailCell);
    ["Thời điểm", "Thao tác", "Đối tượng", "Chi tiết"]
      .forEach((label, index) => { row.children[index].dataset.label = label; });
    body.append(row);
  }
}

function render(data) {
  dashboard = data;
  document.querySelector("#current-day").textContent = data.date_utc;
  document.querySelector("#total-chats").textContent = `${data.usage.chats_total} / ${data.settings.global_daily_chats}`;
  document.querySelector("#user-chats").textContent = data.usage.chats_users;
  document.querySelector("#guest-chats").textContent = data.usage.chats_guests;
  document.querySelector("#total-conversations").textContent = `${data.usage.conversations_total} / ${data.settings.global_daily_conversations}`;
  renderSettings(data.settings);
  renderUsers(data.users, data.settings);
  renderGuests(data.guests, data.settings);
  renderAudit(data.audit);
}

async function loadDashboard() {
  render(await api("/api/admin/overview"));
}

document.querySelector("#settings-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = event.currentTarget.querySelector("button[type=submit]");
  button.disabled = true;
  try {
    const values = Object.fromEntries(new FormData(event.currentTarget).entries());
    for (const key of Object.keys(values)) values[key] = Number(values[key]);
    await api("/api/admin/settings", { method: "PATCH", body: JSON.stringify(values) });
    await loadDashboard();
    showNotice("Đã cập nhật quota. Mức mới được áp dụng ngay.");
  } catch (error) { showNotice(error.message, true); }
  finally { button.disabled = false; }
});

document.body.addEventListener("click", async (event) => {
  const button = event.target.closest("button[data-action]");
  if (!button || !dashboard) return;
  const { action, ownerId, uid, reset } = button.dataset;
  if (action === "reset-usage") {
    const description = reset === "chats" ? "lượt chat hôm nay" : "lượt tạo hội thoại hôm nay";
    if (!window.confirm(`Đặt lại ${description} cho ${ownerId.startsWith("user:") ? "tài khoản này" : "khách này"}?`)) return;
  }
  button.disabled = true;
  try {
    if (action === "reset-usage") {
      await api("/api/admin/usage/reset", {
        method: "POST",
        body: JSON.stringify({
          owner_id: ownerId,
          reset_chats: reset === "chats",
          reset_conversations: reset === "conversations",
        }),
      });
      showNotice("Đã reset lượt trong ngày UTC hiện tại.");
    } else if (action === "save-user-quota") {
      const row = button.closest("tr");
      const [chatInput, conversationInput] = row.querySelectorAll(".override-input");
      const values = {
        daily_chats: Number(chatInput.value || dashboard.settings.user_daily_chats),
        daily_conversations: Number(conversationInput.value || dashboard.settings.user_daily_conversations),
      };
      await api(`/api/admin/users/${encodeURIComponent(uid)}/quota`, {
        method: "PUT", body: JSON.stringify(values),
      });
      showNotice("Đã lưu quota riêng cho tài khoản.");
    } else if (action === "clear-user-quota") {
      if (!window.confirm("Bỏ quota riêng và dùng lại hạn mức chung cho tài khoản này?")) return;
      await api(`/api/admin/users/${encodeURIComponent(uid)}/quota`, { method: "DELETE" });
      showNotice("Đã chuyển tài khoản về quota chung.");
    }
    await loadDashboard();
  } catch (error) { showNotice(error.message, true); }
  finally { button.disabled = false; }
});

loadDashboard().catch((error) => showNotice(error.message, true));
