(function () {
  'use strict';

  // Public API base URL. Update this to point at the hosted chatbot backend
  // when deployed. Do not put API keys here.
  const API_BASE_URL = 'http://127.0.0.1:8000';

  const CHAT_ENDPOINT = API_BASE_URL + '/api/v1/chat';
  const HEALTH_ENDPOINT = API_BASE_URL + '/health';

  // Backend limits (mirrors app/schemas/chat.py)
  const MAX_MESSAGE_LENGTH = 1000;
  const MAX_HISTORY_MESSAGES = 10;
  // Keep the UI responsive in local mode; LLM mode may take longer.
  const REQUEST_TIMEOUT_MS = 30000;

  const PHONE = '03 5221 5577';

  // ---- DOM ----
  const chatMessages = document.getElementById('chatMessages');
  const chatInput = document.getElementById('chatInput');
  const chatSend = document.getElementById('chatSend');
  const clearChat = document.getElementById('clearChat');
  const sidebarToggle = document.getElementById('sidebarToggle');
  const sidebarClose = document.getElementById('sidebarClose');
  const mobileChatClose = document.getElementById('mobileChatClose');
  const chatSidebar = document.getElementById('chatSidebar');
  const statusDot = document.querySelector('.chat-status-dot');
  const statusText = document.querySelector('.chat-area-header-info span');
  const suggestionChips = document.querySelectorAll('.chat-suggestion-chip');

  // ---- STATE ----
  let conversationHistory = [];
  let isPending = false;
  let currentRequest = null; // AbortController
  let conversationId = 0;    // increments on New Chat to discard stale replies

  // ---- INIT: connectivity check ----
  setStatus('checking', 'Connecting\u2026');
  checkConnectivity();

  function setStatus(state, label) {
    if (statusDot) {
      statusDot.classList.toggle('chat-status-dot--offline', state === 'offline');
      statusDot.classList.toggle('chat-status-dot--checking', state === 'checking');
    }
    if (statusText) statusText.textContent = label;
  }

  async function checkConnectivity() {
    // Do not claim we are online before confirming a connection works.
    let online = false;
    try {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
      const res = await fetch(HEALTH_ENDPOINT, { signal: controller.signal });
      clearTimeout(timer);
      online = res.ok;
    } catch (_err) {
      online = false;
    }
    if (online) {
      setStatus('online', 'Online');
    } else {
      setStatus('offline', 'Offline \u2014 cannot connect');
    }
  }

  // ---- SIDEBAR (mobile) ----
  function setSidebarOpen(isOpen) {
    if (!chatSidebar) return;
    chatSidebar.classList.toggle('is-open', isOpen);
    if (sidebarToggle) sidebarToggle.classList.toggle('is-active', isOpen);
    if (mobileChatClose) mobileChatClose.classList.toggle('is-visible', isOpen);
    if (sidebarToggle) {
      sidebarToggle.setAttribute('aria-label', isOpen ? 'Close AI chat panel' : 'Open AI chat panel');
    }
  }

  if (sidebarToggle) sidebarToggle.addEventListener('click', function () {
    setSidebarOpen(!chatSidebar.classList.contains('is-open'));
  });
  if (sidebarClose) sidebarClose.addEventListener('click', function () { setSidebarOpen(false); });
  if (mobileChatClose) mobileChatClose.addEventListener('click', function () { setSidebarOpen(false); });

  document.addEventListener('click', function (e) {
    if (window.innerWidth < 768 && chatSidebar && chatSidebar.classList.contains('is-open') &&
        !chatSidebar.contains(e.target) && sidebarToggle && !sidebarToggle.contains(e.target)) {
      setSidebarOpen(false);
    }
  });

  // ---- AUTO-RESIZE INPUT ----
  chatInput.addEventListener('input', function () {
    chatInput.style.height = 'auto';
    chatInput.style.height = Math.min(chatInput.scrollHeight, 120) + 'px';
    chatSend.disabled = chatInput.value.trim() === '' || isPending;
  });

  // ---- SEND ON ENTER ----
  chatInput.addEventListener('keydown', function (e) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      if (!chatSend.disabled) sendMessage();
    }
  });
  chatSend.addEventListener('click', sendMessage);

  // ---- SUGGESTION CHIPS ----
  suggestionChips.forEach(function (chip) {
    chip.addEventListener('click', function () {
      if (isPending) return;
      chatInput.value = chip.dataset.message;
      chatInput.dispatchEvent(new Event('input'));
      sendMessage();
    });
  });

  // ---- NEW CHAT ----
  clearChat.addEventListener('click', function () {
    // Cancel any pending request and invalidate stale in-flight replies.
    if (currentRequest) currentRequest.abort();
    currentRequest = null;
    conversationId += 1;
    conversationHistory = [];
    isPending = false;
    chatSend.disabled = chatInput.value.trim() === '';
    chatMessages.innerHTML = '';
    addStaticAIMessage(
      '<p>Welcome back! What can I help you with?</p>'
    );
  });

  // ---- SEND MESSAGE ----
  function sendMessage() {
    const text = chatInput.value.trim();
    if (!text || isPending) return;

    const myConversationId = conversationId;
    const controller = new AbortController();
    currentRequest = controller;
    const timer = setTimeout(function () { controller.abort(); }, REQUEST_TIMEOUT_MS);

    isPending = true;
    chatSend.disabled = true;
    chatInput.value = '';
    chatInput.style.height = 'auto';

    addUserMessage(text);

    // History must not include the current message and must respect limits.
    const history = buildHistoryPayload();
    const payload = {
      message: text.slice(0, MAX_MESSAGE_LENGTH),
      conversation_history: history
    };

    const { wrapper, bubble } = createAIBubble();
    bubble.appendChild(createTypingIndicator());
    scrollToBottom();

    fetch(CHAT_ENDPOINT, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: controller.signal,
      body: JSON.stringify(payload)
    })
      .then(function (res) {
        return res.json().catch(function () {
          throw new Error('Malformed response');
        }).then(function (data) {
          return { status: res.status, data: data };
        });
      })
      .then(function ({ status, data }) {
        if (myConversationId !== conversationId) return; // stale conversation
        if (!isValidResponse(data) || data.source === 'llm_error') {
          // Even if the HTTP status is 200, treat source=llm_error as a failure.
          renderAssistantError(bubble);
          if (isValidResponse(data)) conversationHistory.push({ role: 'assistant', content: data.answer });
          return;
        }
        renderAssistantReply(bubble, data);
        conversationHistory.push({ role: 'assistant', content: safeHistoryContent(data.answer) });
        // Update connectivity status based on a real exchange.
        setStatus('online', 'Online');
      })
      .catch(function (err) {
        if (myConversationId !== conversationId) return;
        if (err && err.name === 'AbortError') {
          renderNetworkError(bubble, 'taking too long');
        } else {
          renderNetworkError(bubble, 'could not connect');
        }
      })
      .finally(function () {
        clearTimeout(timer);
        if (currentRequest === controller) currentRequest = null;
        if (myConversationId === conversationId) {
          isPending = false;
          chatSend.disabled = chatInput.value.trim() === '';
        }
      });
  }

  // ---- HISTORY / LIMITS ----
  function buildHistoryPayload() {
    return conversationHistory.slice(-MAX_HISTORY_MESSAGES).map(function (m) {
      return { role: m.role, content: safeHistoryContent(m.content) };
    });
  }

  function safeHistoryContent(content) {
    return String(content).slice(0, MAX_MESSAGE_LENGTH);
  }

  // ---- RESPONSE VALIDATION ----
  function isValidResponse(data) {
    return !!(data && typeof data === 'object' && typeof data.answer === 'string' && data.answer.trim() !== '');
  }

  function isValidBookingUrl(url) {
    try {
      const parsed = new URL(url, API_BASE_URL);
      return parsed.protocol === 'http:' || parsed.protocol === 'https:';
    } catch (_err) {
      return false;
    }
  }

  // ---- RENDERING (safe; never inject untrusted text via innerHTML) ----
  function renderAssistantReply(bubble, data) {
    bubble.textContent = '';
    const paragraph = document.createElement('p');
    paragraph.textContent = data.answer;
    bubble.appendChild(paragraph);

    const extra = [];
    if (data.booking_url && isValidBookingUrl(data.booking_url)) {
      const link = document.createElement('a');
      link.href = data.booking_url;
      link.target = '_blank';
      link.rel = 'noopener noreferrer';
      link.className = 'chat-booking-link';
      link.textContent = 'View current rates & availability';
      extra.push(link);
    }
    if (data.requires_staff_contact) {
      extra.push(createContactHint());
    }
    if (data.source === 'llm') {
      // Only attribute a generative model when the backend actually used an LLM.
      const tag = document.createElement('span');
      tag.className = 'chat-source-tag';
      tag.textContent = 'AI-generated';
      extra.push(tag);
    }
    extra.forEach(function (node) { bubble.appendChild(node); });
  }

  function renderAssistantError(bubble) {
    bubble.textContent = '';
    const p = document.createElement('p');
    p.textContent = "I'm sorry, but my assistant service isn't responding right now. Please try again, or contact Eastern Sands Motel on " + PHONE + '.';
    bubble.appendChild(p);
    bubble.appendChild(createContactHint());
  }

  function renderNetworkError(bubble, reason) {
    bubble.textContent = '';
    const p = document.createElement('p');
    p.textContent = "Sorry, I " + reason + " right now. Please check your connection and try again, or call " + PHONE + '.';
    bubble.appendChild(p);
    bubble.appendChild(createContactHint());
  }

  function createContactHint() {
    const p = document.createElement('p');
    p.className = 'chat-contact-hint';
    p.textContent = 'To confirm details or book by phone, call ' + PHONE + '.';
    return p;
  }

  // ---- MESSAGE CREATION ----
  function addUserMessage(text) {
    const wrapper = document.createElement('div');
    wrapper.className = 'chat-message chat-message--user';

    const bubble = document.createElement('div');
    bubble.className = 'chat-bubble chat-bubble--user';
    const p = document.createElement('p');
    p.textContent = text;
    bubble.appendChild(p);

    const avatar = document.createElement('div');
    avatar.className = 'chat-avatar chat-avatar--user';
    avatar.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"><path d="M20 21v-2a4 4 0 00-4-4H8a4 4 0 00-4 4v2"/><circle cx="12" cy="7" r="4"/></svg>';

    wrapper.appendChild(bubble);
    wrapper.appendChild(avatar);
    chatMessages.appendChild(wrapper);
    scrollToBottom();
  }

  function addStaticAIMessage(html) {
    const { bubble } = createAIBubble();
    // Only used for trusted, hard-coded welcome messages.
    bubble.innerHTML = html;
    scrollToBottom();
  }

  function createAIBubble() {
    const wrapper = document.createElement('div');
    wrapper.className = 'chat-message chat-message--ai';

    const avatar = document.createElement('div');
    avatar.className = 'chat-avatar chat-avatar--ai';
    avatar.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2a7 7 0 017 7c0 3-2 5.5-4 7.5L12 20l-3-3.5C7 14.5 5 12 5 9a7 7 0 017-7z"/><circle cx="12" cy="9" r="2.5"/></svg>';

    const bubble = document.createElement('div');
    bubble.className = 'chat-bubble chat-bubble--ai';

    wrapper.appendChild(avatar);
    wrapper.appendChild(bubble);
    chatMessages.appendChild(wrapper);
    return { wrapper: wrapper, bubble: bubble };
  }

  function createTypingIndicator() {
    const div = document.createElement('div');
    div.className = 'chat-typing';
    div.innerHTML = '<span></span><span></span><span></span>';
    return div;
  }

  function scrollToBottom() {
    requestAnimationFrame(function () {
      chatMessages.scrollTop = chatMessages.scrollHeight;
    });
  }
})();
