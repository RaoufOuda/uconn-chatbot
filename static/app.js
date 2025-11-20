// static/app.js
//
// Minimal vanilla JS to handle the chat UI:
// - sendMessage() posts to /api/chat
// - appends user and assistant messages
// - shows sources under assistant responses
// - keeps track of a session_id for conversational memory

let sessionId = null;
let isSending = false;

document.addEventListener("DOMContentLoaded", () => {
  const input = document.getElementById("chat-input");
  const sendButton = document.getElementById("send-button");

  sendButton.addEventListener("click", () => {
    sendMessage();
  });

  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  });
});

function setError(message) {
  const banner = document.getElementById("error-banner");
  if (!message) {
    banner.classList.add("hidden");
    banner.textContent = "";
    return;
  }
  banner.textContent = message;
  banner.classList.remove("hidden");
}

function appendMessage(role, text, sources = []) {
  const container = document.getElementById("chat-messages");
  const wrapper = document.createElement("div");
  const isUser = role === "user";

  wrapper.className = isUser ? "flex justify-end" : "flex justify-start";

  const bubble = document.createElement("div");
  bubble.className =
    "max-w-[80%] px-3 py-2 rounded-2xl text-sm whitespace-pre-line break-words";

  if (isUser) {
    bubble.className +=
      " bg-uconnNavy text-white rounded-br-sm shadow-sm text-sm";
  } else {
    bubble.className +=
      " bg-gray-100 text-gray-900 border border-gray-200 rounded-bl-sm";
  }

  bubble.textContent = text;

  wrapper.appendChild(bubble);
  container.appendChild(wrapper);

  // Show sources under assistant messages, if any.
  if (!isUser && sources && sources.length > 0) {
    const sourcesDiv = document.createElement("div");
    sourcesDiv.className =
      "flex justify-start mt-1 mb-1 text-[11px] text-uconnGrey ml-2";
    sourcesDiv.textContent = "Sources: " + sources.join(", ");
    container.appendChild(sourcesDiv);
  }

  // Auto-scroll to bottom
  container.scrollTop = container.scrollHeight;
}

function appendLoadingBubble() {
  const container = document.getElementById("chat-messages");
  const wrapper = document.createElement("div");
  wrapper.id = "assistant-loading";
  wrapper.className = "flex justify-start";

  const bubble = document.createElement("div");
  bubble.className =
    "max-w-[80%] px-3 py-2 rounded-2xl rounded-bl-sm text-sm bg-gray-100 text-gray-700 border border-gray-200 flex items-center gap-2";

  const dots = document.createElement("span");
  dots.textContent = "Thinking";

  const dotSpan = document.createElement("span");
  dotSpan.className = "inline-flex gap-1";
  dotSpan.innerHTML =
    '<span class="w-1.5 h-1.5 bg-uconnGrey rounded-full animate-pulse"></span>' +
    '<span class="w-1.5 h-1.5 bg-uconnGrey rounded-full animate-pulse"></span>' +
    '<span class="w-1.5 h-1.5 bg-uconnGrey rounded-full animate-pulse"></span>';

  bubble.appendChild(dots);
  bubble.appendChild(dotSpan);

  wrapper.appendChild(bubble);
  container.appendChild(wrapper);

  container.scrollTop = container.scrollHeight;
}

function removeLoadingBubble() {
  const loading = document.getElementById("assistant-loading");
  if (loading) {
    loading.remove();
  }
}

async function sendMessage() {
  if (isSending) return;

  const input = document.getElementById("chat-input");
  const sendButton = document.getElementById("send-button");
  const text = input.value.trim();

  if (!text) return;

  setError("");

  // Append user message immediately
  appendMessage("user", text);

  // Clear input & disable send button while we wait.
  input.value = "";
  input.focus();
  sendButton.disabled = true;
  isSending = true;
  appendLoadingBubble();

  try {
    const payload = { message: text };
    if (sessionId) {
      payload.session_id = sessionId;
    }

    const resp = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });

    const data = await resp.json();

    removeLoadingBubble();

    if (!resp.ok) {
      const errorMsg =
        data && data.error
          ? data.error
          : "Something went wrong. Please try again.";
      setError(errorMsg);
      return;
    }

    // Store the session id so the backend can keep track of context.
    if (data.session_id) {
      sessionId = data.session_id;
    }

    appendMessage("assistant", data.reply || "", data.sources || []);
  } catch (err) {
    console.error(err);
    removeLoadingBubble();
    setError(
      "Network error while talking to the chatbot. Please check your connection and try again."
    );
  } finally {
    isSending = false;
    const sendButtonFinal = document.getElementById("send-button");
    if (sendButtonFinal) {
      sendButtonFinal.disabled = false;
    }
  }
}
