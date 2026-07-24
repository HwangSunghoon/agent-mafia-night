// @ts-check

/** @returns {any} */
const $ = (id) => document.getElementById(id);
const SESSION_KEY = "mafia-night-session";

/** @type {any} */
let session = null;
/** @type {any} */
let state = null;
let socket = null;
let busy = false;
let typingPlayer = null;
let countdownTimer = null;
let lastEnteredName = "";
let selectedReply = null;
let draftText = "";
let renderedPhase = null;
let renderedAlive = null;
let sceneTimer = null;
let sceneActive = false;
const sceneQueue = [];
let visibleVoteDeadline = null;
let visibleVoteRound = null;
let selectedVoteTarget = null;
let selectedNightTarget = null;
let renderedActionKind = null;
let draftStatusTimer = null;
let bubbleTimer = null;
let privateInfoExpanded = false;
const seenInvestigationResults = new Set();
const seenEliminationEvents = new Set();
const bubbleDeadlines = new Map();
const speechKinds = new Set(["speech", "rebuttal", "final_statement", "candidate_defense", "reaction"]);
const systemEventKinds = new Set([
  "vote", "vote_start", "vote_reveal_start", "nomination_vote_start", "nomination_runoff",
  "nomination_result", "execution_vote_start", "execution_vote_result", "elimination",
  "night_start", "night_complete", "night_kill", "doctor_save",
  "morning", "game_start", "game_end",
]);

const phaseNames = {
  role_assignment: "역할 배정",
  discussion: "낮 토론",
  rebuttal: "반론",
  final_statement: "최종 발언",
  vote: "투표",
  nomination_vote: "후보 지목 투표",
  candidate_defense: "최후 변론",
  execution_vote: "처형 찬반 투표",
  execution: "처형",
  win_check: "승리 판정",
  night: "밤",
  morning: "아침",
  finished: "게임 종료",
};

const roleNames = { mafia: "마피아", citizen: "시민", police: "경찰", doctor: "의사", hidden: "비공개" };
const roleDescriptions = {
  citizen: "대화와 투표 기록을 살펴 마피아를 찾아내세요. 시민 팀이 모두 협력해야 합니다.",
  mafia: "동료와 함께 시민 사이에 숨어 살아남으세요. 밤에는 제거할 대상을 선택합니다.",
  police: "밤마다 한 명을 조사해 마피아인지 확인할 수 있습니다. 결과를 언제 공개할지 신중하게 판단하세요.",
  doctor: "밤마다 생존자 한 명을 보호할 수 있습니다. 자기 자신도 보호할 수 있습니다.",
};
const roleObjectives = {
  citizen: "목표: 토론과 투표로 마피아 두 명을 모두 찾아내세요.",
  mafia: "목표: 정체를 숨기고 시민 팀과 같은 수가 될 때까지 살아남으세요.",
  police: "목표: 밤의 조사 결과를 활용해 마피아를 찾아내세요.",
  doctor: "목표: 밤마다 공격받을 것 같은 참가자를 보호하세요.",
};
const roleSymbols = { citizen: "◆", mafia: "♠", police: "◎", doctor: "+" };
const villagerSprites = [
  new URL("./assets/villager-1-v1.png", import.meta.url).href,
  new URL("./assets/villager-2-v1.png", import.meta.url).href,
  new URL("./assets/villager-3-v1.png", import.meta.url).href,
  new URL("./assets/villager-4-v1.png", import.meta.url).href,
  new URL("./assets/villager-5-v1.png", import.meta.url).href,
  new URL("./assets/villager-6-v1.png", import.meta.url).href,
  new URL("./assets/villager-7-v1.png", import.meta.url).href,
  new URL("./assets/villager-8-v1.png", import.meta.url).href,
];

function hueFor(id) {
  return String([...String(id)].reduce((sum, char) => sum + char.charCodeAt(0) * 17, 0) % 360);
}

function initial(name) {
  return [...String(name)].slice(-2).join("");
}

function showScreen(name) {
  for (const id of ["entry", "lobby", "game"]) $(id).classList.toggle("hidden", id !== name);
  document.body.classList.toggle("game-active", name === "game");
  if (name !== "game") setLogOpen(false);
}

function setLogOpen(open) {
  document.body.classList.toggle("log-open", open);
  $("logToggle").setAttribute("aria-expanded", String(open));
}

function toast(message) {
  const el = $("toast");
  el.textContent = message;
  el.classList.add("show");
  setTimeout(() => el.classList.remove("show"), 2300);
}

async function api(path, options = {}) {
  const headers = { "Content-Type": "application/json", ...(options.headers || {}) };
  if (session?.token) headers["X-Game-Token"] = session.token;
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 20000);
  try {
    const response = await fetch(path, { ...options, headers, signal: controller.signal });
    const body = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(body.detail || "요청을 처리하지 못했습니다.");
    return body;
  } catch (error) {
    if (error.name === "AbortError") throw new Error("서버 응답이 지연되고 있습니다. 잠시 후 다시 확인해 주세요.");
    throw error;
  } finally {
    clearTimeout(timeout);
  }
}

function saveSession() {
  localStorage.setItem(SESSION_KEY, JSON.stringify(session));
}

function clearSession() {
  reportDraftStatus(false);
  localStorage.removeItem(SESSION_KEY);
  session = null;
  state = null;
  if (socket) socket.close();
  socket = null;
  typingPlayer = null;
  selectedReply = null;
  selectedVoteTarget = null;
  selectedNightTarget = null;
  draftText = "";
  seenInvestigationResults.clear();
  seenEliminationEvents.clear();
  bubbleDeadlines.clear();
  clearTimeout(sceneTimer);
  sceneQueue.length = 0;
  sceneActive = false;
  visibleVoteDeadline = null;
  visibleVoteRound = null;
  clearTimeout(draftStatusTimer);
  clearTimeout(bubbleTimer);
  $("sceneOverlay").classList.add("hidden");
}

function reportDraftStatus(active) {
  clearTimeout(draftStatusTimer);
  if (socket?.readyState === WebSocket.OPEN) {
    socket.send(JSON.stringify({ type: "draft.status", active: Boolean(active) }));
  }
  if (active) {
    draftStatusTimer = setTimeout(
      () => reportDraftStatus(Boolean(draftText.trim())),
      2000,
    );
  }
}

function loadSession() {
  try { return JSON.parse(localStorage.getItem(SESSION_KEY)); } catch { return null; }
}

async function enterGame(event) {
  event.preventDefault();
  const name = $("playerName").value.trim().replace(/\s+/g, " ");
  if (!name || busy) return;
  busy = true;
  $("enterButton").disabled = true;
  $("entryError").textContent = "";
  try {
    const result = await api("/api/play", { method: "POST", body: JSON.stringify({ name }) });
    session = { gameId: result.game_id, token: result.token };
    state = result.state;
    lastEnteredName = name;
    saveSession();
    await playLobbySequence();
    connectSocket();
    showGame();
  } catch (error) {
    $("entryError").textContent = error.message;
  } finally {
    busy = false;
    $("enterButton").disabled = !$("playerName").value.trim();
  }
}

async function playLobbySequence() {
  showScreen("lobby");
  const root = $("lobbyPlayers");
  root.replaceChildren();
  state.players.forEach((player, index) => {
    const item = document.createElement("div");
    item.className = "lobby-player";
    item.style.animationDelay = `${index * 70}ms`;
    const avatar = document.createElement("div");
    avatar.className = "avatar";
    avatar.style.setProperty("--avatar-hue", hueFor(player.id));
    avatar.textContent = initial(player.name);
    const label = document.createElement("span");
    label.textContent = player.name;
    item.append(avatar, label);
    root.appendChild(item);
  });
  const messages = [
    `${state.me.name}님이 입장했습니다.`,
    "8명의 참가자가 모두 모였습니다.",
    "역할을 배정하고 있습니다...",
  ];
  for (const message of messages) {
    $("lobbyMessage").textContent = message;
    await new Promise((resolve) => setTimeout(resolve, 520));
  }
}

async function resumeGame() {
  session = loadSession();
  if (!session) return;
  try {
    state = await api(`/api/play/${session.gameId}`);
    connectSocket();
    showGame();
  } catch {
    clearSession();
    toast("진행 중인 게임을 복구하지 못했습니다.");
    showScreen("entry");
  }
}

function connectSocket() {
  if (!session) return;
  if (socket) socket.close();
  const protocol = location.protocol === "https:" ? "wss" : "ws";
  socket = new WebSocket(
    `${protocol}://${location.host}/ws/play/${session.gameId}`,
    ["game-token", session.token],
  );
  socket.onmessage = (event) => {
    const payload = JSON.parse(event.data);
    if (payload.type === "participant.typing") {
      typingPlayer = payload.name;
      renderParticipants();
      return;
    }
    if (payload.event) {
      if (payload.revision <= (state.revision || 0)) return;
      if (payload.event_index === state.events.length && payload.revision === (state.revision || 0) + 1) {
        state.events.push(payload.event);
        state.round = payload.round;
        state.phase = payload.phase;
        state.processing = payload.processing;
        state.revision = payload.revision;
        typingPlayer = null;
        render();
      } else {
        api(`/api/play/${session.gameId}`).then((snapshot) => { state = snapshot; render(); }).catch(() => {});
      }
      return;
    }
    if (payload.state) {
      if ((payload.state.revision || 0) < (state?.revision || 0)) return;
      state = payload.state;
      typingPlayer = null;
      render();
    }
  };
  socket.onopen = () => {
    $("connectionLabel").innerHTML = "<i></i> 연결됨";
    $("connectionLabel").classList.remove("offline");
    if (draftText.trim()) reportDraftStatus(true);
  };
  socket.onclose = () => {
    $("connectionLabel").textContent = "재연결 중";
    $("connectionLabel").classList.add("offline");
    if (!session || state?.phase === "finished") return;
    setTimeout(() => session && connectSocket(), 1800);
  };
}

function showGame() {
  showScreen("game");
  seenInvestigationResults.clear();
  for (const [id, result] of Object.entries(state?.me?.investigation_results || {})) {
    seenInvestigationResults.add(`${id}:${result}`);
  }
  for (const event of state?.events || []) {
    if (event.kind === "elimination") seenEliminationEvents.add(event.id);
  }
  render();
  if (state.action?.kind === "role_ack") showRole(true);
}

function render() {
  if (!state) return;
  if (renderedPhase && state.phase === "night" && renderedPhase !== "night") {
    draftText = "";
    selectedReply = null;
    reportDraftStatus(false);
  }
  if (["vote", "nomination_vote"].includes(renderedPhase) && !["vote", "nomination_vote"].includes(state.phase)) {
    selectedVoteTarget = null;
  }
  const actionKind = state.action?.kind || null;
  const showNightActionIntro = state.phase === "night"
    && ["night_kill", "investigate", "protect"].includes(actionKind)
    && renderedActionKind !== actionKind;
  if (renderedActionKind && renderedActionKind !== actionKind) selectedNightTarget = null;
  renderedActionKind = actionKind;
  if (renderedPhase && renderedPhase !== state.phase) showPhaseScene(state.phase);
  if (showNightActionIntro) showNightInstruction(actionKind);
  renderedPhase = state.phase;
  const latestElimination = [...state.events].reverse().find((event) => event.kind === "elimination");
  const newElimination = latestElimination && !seenEliminationEvents.has(latestElimination.id);
  if (newElimination) {
    seenEliminationEvents.add(latestElimination.id);
    if (latestElimination.target === state.me.id) {
      const eliminated = state.players.find((player) => player.id === latestElimination.target);
      showEliminationScene(eliminated?.name || "참가자", true);
    }
  } else if (renderedAlive === true && !state.me.alive) {
    showDeathScene();
  }
  renderedAlive = state.me.alive;
  $("game").classList.toggle("night", state.phase === "night");
  $("game").dataset.phase = state.phase;
  $("dayLabel").textContent = `${state.round}일 차`;
  $("phaseLabel").textContent = phaseNames[state.phase] || state.phase;
  const phaseIcon = state.phase === "night" ? "☾" : ["vote", "nomination_vote", "candidate_defense", "execution_vote", "execution"].includes(state.phase) ? "✋" : state.phase === "finished" ? "◆" : "☀";
  $("game").querySelector(".hud-icon").textContent = phaseIcon;
  const alive = state.players.filter((player) => player.alive).length;
  $("aliveLabel").textContent = `생존 ${alive}명`;
  $("spectatorBanner").classList.toggle("hidden", !state.spectating);
  renderParticipants();
  renderMessages();
  renderAction();
  renderVoteSummary();
  renderPrivateInfo();
  renderVoteWarning();
  renderInvestigationResult();
  startCountdown();
  if (state.phase === "finished") renderResult();
}

function showPhaseScene(phase) {
  const scene = {
    night: ["모두 눈을 감아주세요", `${state.round}일 차 밤`],
    morning: ["밤의 결과를 확인합니다", "아침이 밝았습니다"],
    nomination_vote: ["처형 후보를 정합니다", "후보 지목 투표"],
    candidate_defense: ["지목된 참가자의 말을 듣습니다", "최후 변론"],
    execution_vote: ["최후 변론이 끝났습니다", "처형 찬반 투표"],
    discussion: ["생존자들의 대화가 시작됩니다", `${state.round}일 차 낮`],
  }[phase];
  if (!scene) return;
  enqueueScene({ kicker: scene[0], title: scene[1], kind: phase, death: false }, phase === "night" ? 2300 : 1800);
}

function enqueueScene(scene, duration) {
  sceneQueue.push({ scene, duration });
  if (!sceneActive) playNextScene();
}

function playNextScene() {
  const next = sceneQueue.shift();
  if (!next) { sceneActive = false; return; }
  sceneActive = true;
  const overlay = $("sceneOverlay");
  overlay.dataset.scene = next.scene.kind;
  overlay.classList.toggle("death-scene", Boolean(next.scene.death));
  $("sceneKicker").textContent = next.scene.kicker;
  $("sceneTitle").textContent = next.scene.title;
  overlay.classList.remove("hidden");
  clearTimeout(sceneTimer);
  sceneTimer = setTimeout(() => {
    overlay.classList.add("hidden");
    overlay.classList.remove("death-scene");
    sceneActive = false;
    playNextScene();
  }, next.duration);
}

function showEliminationScene(name, isMe) {
  enqueueScene({
    kicker: isMe ? "처형이 결정되었습니다" : "투표 결과",
    title: isMe ? "처형되었습니다" : `${name} 처형`,
    kind: "execution-death",
    death: true,
  }, isMe ? 3200 : 2500);
}

function showDeathScene() {
  enqueueScene({ kicker: "당신의 게임은 끝났습니다", title: "사망했습니다", kind: "death", death: true }, 2200);
}

function showNightInstruction(kind) {
  const scene = {
    night_kill: ["마피아는 눈을 뜨고", "누구를 지목할지 정해 주세요"],
    protect: ["의사는 눈을 뜨고", "누구를 살릴지 정해 주세요"],
    investigate: ["경찰은 눈을 뜨고", "누구를 조사할지 정해 주세요"],
  }[kind];
  if (!scene) return;
  enqueueScene({ kicker: scene[0], title: scene[1], kind: "night", death: false }, 3000);
}

function renderParticipants() {
  const root = $("participants");
  root.replaceChildren();
  const actionableKinds = new Set(["vote", "nomination_vote", "night_kill", "investigate", "protect"]);
  const kind = state.action?.kind;
  const targetIds = new Set((state.action?.targets || []).map((target) => target.id));
  const showConversation = ["discussion", "rebuttal", "final_statement", "candidate_defense"].includes(state.phase);
  const recentSpeeches = new Map();
  if (showConversation) {
    for (const event of state.events.slice(-16)) {
      if (event.actor && speechKinds.has(event.kind)) {
        recentSpeeches.set(event.actor, event);
      }
    }
  }
  const now = Date.now();
  const latestSpeeches = [...state.events]
    .reverse()
    .filter((event) => event.actor && speechKinds.has(event.kind))
    .slice(0, 2);
  for (const event of latestSpeeches) {
    if (!bubbleDeadlines.has(event.id)) bubbleDeadlines.set(event.id, now + 3200);
  }
  const visibleSpeechIds = new Set(
    latestSpeeches.filter((event) => (bubbleDeadlines.get(event.id) || 0) > now).map((event) => event.id),
  );
  clearTimeout(bubbleTimer);
  const nextExpiry = Math.min(
    ...latestSpeeches.map((event) => bubbleDeadlines.get(event.id) || 0).filter((deadline) => deadline > now),
  );
  if (Number.isFinite(nextExpiry)) {
    bubbleTimer = setTimeout(() => state && renderParticipants(), nextExpiry - now + 20);
  }

  state.players.forEach((player, seat) => {
    const selectable = player.alive && actionableKinds.has(kind) && targetIds.has(player.id);
    const replyable = player.alive && player.id !== state.me.id && state.me.alive && kind === "speech" && showConversation;
    const selected = (["vote", "nomination_vote"].includes(kind) ? selectedVoteTarget : selectedNightTarget) === player.id;
    const isTyping = typingPlayer === player.name;
    const row = document.createElement("button");
    row.type = "button";
    row.dataset.seat = String(seat);
    row.dataset.playerId = player.id;
    row.className = `participant${player.alive ? "" : " dead"}${player.id === state.me.id ? " mine" : ""}${selectable ? " selectable" : ""}${replyable ? " replyable" : ""}${selected ? " selected" : ""}${isTyping ? " is-typing" : ""}`;
    row.style.setProperty("--avatar-hue", hueFor(player.id));
    row.setAttribute("aria-label", `${player.name}, ${player.alive ? "생존" : "사망"}${selectable ? ", 선택 가능" : ""}`);
    row.tabIndex = selectable || replyable ? 0 : -1;
    if (["vote", "nomination_vote"].includes(kind)) row.setAttribute("aria-pressed", String(selected));
    if (selectable || replyable) row.addEventListener("click", () => selectStageTarget(player.id));

    const speech = recentSpeeches.get(player.id);
    if (isTyping || (speech && visibleSpeechIds.has(speech.id))) {
      const bubble = document.createElement("div");
      bubble.className = `character-bubble${isTyping ? " typing" : speech.kind === "reaction" ? " reaction" : ""}`;
      if (isTyping) {
        bubble.textContent = "···";
      } else {
        const copy = document.createElement("span");
        copy.className = "bubble-copy";
        copy.textContent = compactStageText(eventMessage(speech).text);
        bubble.appendChild(copy);
        bubble.title = eventMessage(speech).text;
        bubble.addEventListener("click", (event) => {
          event.stopPropagation();
          scrollToMessage(speech.id);
        });
      }
      row.appendChild(bubble);
    }

    row.appendChild(createPixelPerson(player));
    const name = document.createElement("span");
    name.className = "character-name";
    name.textContent = `${player.name}${player.id === state.me.id ? " · 나" : ""}`;
    row.appendChild(name);

    const voteCount = Object.values(state.last_votes || {}).filter((target) => target === player.id).length;
    if (voteCount) {
      const pips = document.createElement("span");
      pips.className = "vote-pips";
      for (let index = 0; index < voteCount; index += 1) pips.appendChild(document.createElement("i"));
      row.appendChild(pips);
    }
    root.appendChild(row);
  });
}

function createPixelPerson(player) {
  const person = document.createElement("span");
  person.className = "pixel-person sprite-person";
  const seat = Math.max(0, state.players.findIndex((item) => item.id === player.id));
  person.style.backgroundImage = `url("${villagerSprites[seat]}")`;
  const knownRole = state.players.find((item) => item.id === player.id)?.role;
  if (knownRole && knownRole !== "hidden") {
    const marker = document.createElement("em");
    marker.className = "role-marker";
    marker.textContent = roleSymbols[knownRole] || "?";
    marker.title = roleNames[knownRole] || knownRole;
    person.appendChild(marker);
  }
  return person;
}

function compactStageText(text) {
  return String(text).replace(/\s+/g, " ").trim();
}

function selectStageTarget(playerId) {
  const kind = state.action?.kind;
  if (["vote", "nomination_vote"].includes(kind)) {
    selectedVoteTarget = playerId;
    renderParticipants();
    renderAction();
    return;
  }
  if (["night_kill", "investigate", "protect"].includes(kind)) {
    selectedNightTarget = playerId;
    renderParticipants();
    renderAction();
    return;
  }
  if (kind === "speech") {
    selectCharacterReply(playerId);
  }
}

function selectCharacterReply(playerId) {
  const player = state.players.find((item) => item.id === playerId);
  if (!player || player.id === state.me.id) return;
  const speechKinds = new Set(["speech", "rebuttal", "final_statement", "reaction"]);
  const recent = [...state.events].reverse().find((event) => event.actor === playerId && speechKinds.has(event.kind));
  selectedReply = {
    id: recent?.id || null,
    playerId: player.id,
    name: player.name,
    text: recent ? eventMessage(recent).text : "새로 말 걸기",
  };
  renderAction();
  setTimeout(() => {
    const input = document.querySelector(".message-form textarea");
    if (input instanceof HTMLElement) input.focus();
  }, 0);
}

function eventMessage(event) {
  if (!event.actor || systemEventKinds.has(event.kind)) return { system: true, text: event.text };
  const player = state.players.find((item) => item.id === event.actor);
  const prefix = player ? `${player.name}: ` : "";
  return { player, text: event.text.startsWith(prefix) ? event.text.slice(prefix.length) : event.text };
}

function playerDisplayName(playerId) {
  return state.players.find((player) => player.id === playerId)?.name || "참가자";
}

function appendVoteTally(card, tally) {
  const entries = Object.entries(tally || {}).sort((a, b) => Number(b[1]) - Number(a[1]));
  if (!entries.length) return;
  const highest = Math.max(...entries.map(([, amount]) => Number(amount)), 1);
  const list = document.createElement("div");
  list.className = "event-vote-tally";
  for (const [targetId, amount] of entries) {
    const row = document.createElement("div");
    row.className = "event-vote-row";
    const name = document.createElement("span");
    name.textContent = playerDisplayName(targetId);
    const bar = document.createElement("i");
    bar.style.setProperty("--vote-width", `${Math.max(10, Number(amount) / highest * 100)}%`);
    const count = document.createElement("strong");
    count.textContent = `${amount}표`;
    row.append(name, bar, count);
    list.appendChild(row);
  }
  card.appendChild(list);
}

function createVoteResultCard(event) {
  const card = document.createElement("section");
  card.className = "system-message vote-result-card";
  const title = document.createElement("strong");
  title.className = "event-card-title";
  const outcome = document.createElement("p");
  outcome.className = "event-card-outcome";

  if (event.kind === "nomination_result") {
    title.textContent = "후보 지목 결과";
    card.appendChild(title);
    appendVoteTally(card, event.metadata?.tally || {});
    outcome.textContent = event.target
      ? `최종 후보 · ${playerDisplayName(event.target)}`
      : event.text.replace(/^재투표 결과:\s*/, "");
  } else {
    const approve = Number(event.metadata?.approve || 0);
    const reject = Number(event.metadata?.reject || 0);
    const passed = Boolean(event.metadata?.passed);
    const eliminated = passed && state.events.some((item) => (
      item.kind === "elimination"
      && item.target === event.target
      && item.metadata?.cause === "execution"
    ));
    title.textContent = "처형 찬반 결과";
    const score = document.createElement("div");
    score.className = "execution-score";
    const approveLabel = document.createElement("span");
    approveLabel.textContent = `찬성 ${approve}`;
    const rejectLabel = document.createElement("span");
    rejectLabel.textContent = `반대 ${reject}`;
    score.append(approveLabel, rejectLabel);
    card.append(title, score);
    outcome.textContent = passed
      ? `${playerDisplayName(event.target)}${eliminated ? "이 처형되었습니다" : "의 처형이 결정되었습니다"}`
      : `${playerDisplayName(event.target)}은 살아남았습니다`;
  }
  card.appendChild(outcome);
  return card;
}

function renderMessages() {
  const root = $("messages");
  const nearBottom = root.scrollHeight - root.scrollTop - root.clientHeight < 100;
  const sameGame = root.dataset.gameId === state.id;
  const renderedCount = sameGame ? Number(root.dataset.renderedCount || 0) : 0;
  const mergedExecutionArrived = state.events.slice(renderedCount).some((event) => (
    event.kind === "elimination" && event.metadata?.cause === "execution"
  ));
  const canAppend = sameGame && renderedCount <= state.events.length && !mergedExecutionArrived;
  const start = canAppend ? renderedCount : 0;
  if (!canAppend) root.replaceChildren();
  for (const event of state.events.slice(start)) {
    const message = eventMessage(event);
    if (message.system) {
      if (
        event.kind === "elimination"
        && event.metadata?.cause === "execution"
        && state.events.some((item) => item.kind === "execution_vote_result" && item.target === event.target)
      ) continue;
      if (["nomination_result", "execution_vote_result"].includes(event.kind)) {
        root.appendChild(createVoteResultCard(event));
        continue;
      }
      const el = document.createElement("div");
      const resultKinds = new Set(["nomination_runoff", "elimination", "night_kill", "doctor_save"]);
      const transitionKinds = new Set([
        "game_start", "discussion_start", "night_start", "night_complete", "morning",
        "nomination_vote_start", "execution_vote_start", "vote_start",
      ]);
      el.className = `system-message${resultKinds.has(event.kind) ? " result-card" : ""}${transitionKinds.has(event.kind) ? " phase-message" : ""}`;
      el.textContent = message.text;
      root.appendChild(el);
      continue;
    }
    const row = document.createElement("div");
    const mine = message.player?.id === state.me.id;
    row.className = `message-row${mine ? " mine" : ""}${event.kind === "reaction" ? " reaction" : ""}`;
    row.dataset.eventId = event.id;
    const avatar = document.createElement("div");
    avatar.className = "avatar";
    avatar.style.setProperty("--avatar-hue", hueFor(message.player?.id));
    avatar.textContent = initial(message.player?.name || "?");
    const content = document.createElement("div");
    content.className = "message-content";
    const name = document.createElement("span");
    name.className = "message-name";
    name.textContent = message.player?.name || "참가자";
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = message.text;
    const replyTo = event.metadata?.reply_to;
    if (replyTo) {
      const original = state.events.find((item) => item.id === replyTo);
      if (original) {
        const preview = document.createElement("button");
        preview.type = "button";
        preview.className = "reply-preview";
        const originalMessage = eventMessage(original);
        preview.textContent = `${originalMessage.player?.name || "참가자"}: ${originalMessage.text}`;
        preview.addEventListener("click", () => scrollToMessage(replyTo));
        content.append(name, preview, bubble);
      } else {
        content.append(name, bubble);
      }
    } else {
      content.append(name, bubble);
    }
    if (
      state.me.alive
      && ["discussion", "rebuttal", "final_statement"].includes(state.phase)
      && ["speech", "rebuttal", "final_statement", "reaction"].includes(event.kind)
    ) {
      const reply = document.createElement("button");
      reply.type = "button";
      reply.className = "reply-button";
      reply.textContent = "답장";
      reply.addEventListener("click", () => {
        selectedReply = { id: event.id, name: message.player?.name || "참가자", text: message.text };
        renderAction();
      });
      content.appendChild(reply);
    }
    row.append(avatar, content);
    root.appendChild(row);
  }
  if (nearBottom || !sameGame) root.scrollTop = root.scrollHeight;
  root.dataset.gameId = state.id;
  root.dataset.renderedCount = String(state.events.length);
}

function scrollToMessage(eventId) {
  setLogOpen(true);
  const row = [...document.querySelectorAll(".message-row")].find((item) => item.getAttribute("data-event-id") === eventId);
  row?.scrollIntoView({ behavior: "smooth", block: "center" });
  if (row) {
    row.animate([{ opacity: .45 }, { opacity: 1 }], { duration: 650 });
  }
}

function promptFor(kind) {
  return {
    speech: "낮 동안 언제든 대화에 참여할 수 있습니다.",
    rebuttal: "반론할 차례입니다. 다른 참가자의 주장에 답해 주세요.",
    final_statement: "투표 전 마지막 의견을 이야기해 주세요.",
    vote: "처형할 사람을 선택해 주세요.",
    nomination_vote: "최후 변론을 들을 후보를 선택해 주세요.",
    candidate_defense: "처형 후보로 지목되었습니다. 최후 변론을 해 주세요.",
    execution_vote: "최후 변론을 들었습니다. 처형 여부를 선택해 주세요.",
    night_kill: "마피아는 일어나 누구를 지목할지 정해 주세요.",
    investigate: "경찰은 일어나 누구를 조사할지 정해 주세요.",
    protect: "의사는 일어나 누구를 살릴지 정해 주세요.",
  }[kind] || "게임이 자동으로 진행 중입니다...";
}

function renderAction() {
  const root = $("actionArea");
  root.replaceChildren();
  root.dataset.kind = state.action?.kind || "waiting";
  if (!state.me.alive) {
    root.classList.add("hidden");
    return;
  }
  root.classList.remove("hidden");
  const kind = state.action?.kind;
  if (!kind || kind === "role_ack") {
    const p = document.createElement("p"); p.className = "waiting-copy";
    const nightProgress = state.phase === "night"
      ? [...state.events].reverse().find((event) => event.kind === "night_progress")
      : null;
    p.textContent = nightProgress
      ? nightProgress.text
      : state.phase === "night"
        ? "밤의 행동을 준비하고 있습니다…"
        : state.processing
          ? "다른 참가자들이 대화를 이어가고 있습니다..."
          : "다른 참가자의 진행을 기다리고 있습니다.";
    root.appendChild(p); return;
  }
  const prompt = document.createElement("p"); prompt.className = "action-prompt"; prompt.textContent = promptFor(kind); root.appendChild(prompt);
  if (["speech", "rebuttal", "final_statement", "candidate_defense"].includes(kind)) {
    if (selectedReply) {
      const replyBox = document.createElement("div"); replyBox.className = "reply-composer";
      const copy = document.createElement("span"); copy.textContent = `${selectedReply.name}에게 답장 · ${selectedReply.text}`;
      const close = document.createElement("button"); close.type = "button"; close.textContent = "×";
      close.addEventListener("click", () => { selectedReply = null; renderAction(); });
      replyBox.append(copy, close); root.appendChild(replyBox);
    }
    const form = document.createElement("form"); form.className = "message-form";
    const input = document.createElement("textarea"); input.maxLength = 500; input.placeholder = "메시지를 입력하세요"; input.required = true; input.value = draftText;
    input.addEventListener("input", () => {
      draftText = input.value;
      reportDraftStatus(Boolean(input.value.trim()));
    });
    input.addEventListener("blur", () => reportDraftStatus(Boolean(draftText.trim())));
    const button = document.createElement("button"); button.type = "submit"; button.textContent = busy ? "전송 중" : "전송"; button.disabled = busy;
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const sent = await submitAction({
        kind: kind === "candidate_defense" ? "candidate_defense" : "speech",
        text: input.value,
        target: selectedReply?.playerId || null,
        reply_to: selectedReply?.id || null,
      });
      if (sent) { draftText = ""; selectedReply = null; reportDraftStatus(false); renderAction(); }
    });
    input.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); form.requestSubmit(); }
    });
    form.append(input, button); root.appendChild(form);
    if (!document.querySelector("textarea:focus")) setTimeout(() => input.focus(), 0);
    return;
  }
  const grid = document.createElement("div"); grid.className = "target-grid";
  for (const target of state.action.targets) {
    const button = document.createElement("button"); button.type = "button"; button.className = "target-button"; button.textContent = target.name;
    button.disabled = busy;
    if (["vote", "nomination_vote"].includes(kind)) {
      button.classList.toggle("selected", selectedVoteTarget === target.id);
      button.addEventListener("click", () => { selectedVoteTarget = target.id; renderParticipants(); renderAction(); });
    } else if (kind === "execution_vote") {
      button.addEventListener("click", async () => {
        await submitAction({ kind, target: target.id });
      });
    } else {
      button.classList.toggle("selected", selectedNightTarget === target.id);
      button.addEventListener("click", () => { selectedNightTarget = target.id; renderParticipants(); renderAction(); });
    }
    grid.appendChild(button);
  }
  root.appendChild(grid);
  if (["vote", "nomination_vote"].includes(kind)) {
    const form = document.createElement("form"); form.className = "vote-form";
    const submit = document.createElement("button"); submit.type = "submit"; submit.className = "primary-button"; submit.textContent = busy ? "투표 중" : "투표하기"; submit.disabled = busy || !selectedVoteTarget;
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const sent = await submitAction({ kind: kind === "vote" ? "nomination_vote" : kind, target: selectedVoteTarget });
      if (sent) selectedVoteTarget = null;
    });
    form.append(submit); root.appendChild(form);
  } else if (kind === "execution_vote") {
    // 찬반 버튼을 누르면 바로 제출되며 개인별 선택은 공개되지 않는다.
  } else {
    const selected = state.action.targets.find((target) => target.id === selectedNightTarget);
    const confirm = document.createElement("button");
    confirm.type = "button";
    confirm.className = "primary-button night-confirm";
    confirm.textContent = selected ? `${selected.name} 선택 확정` : "대상을 먼저 선택하세요";
    confirm.disabled = busy || !selected;
    confirm.addEventListener("click", async () => {
      if (!selectedNightTarget) return;
      const sent = await submitAction({ kind, target: selectedNightTarget });
      if (sent) selectedNightTarget = null;
    });
    root.appendChild(confirm);
  }
}

async function submitAction(action) {
  if (busy) return false;
  busy = true;
  renderAction();
  try {
    const snapshot = await api(`/api/play/${session.gameId}/actions`, { method: "POST", body: JSON.stringify(action) });
    if ((snapshot.revision || 0) >= (state?.revision || 0)) state = snapshot;
    render();
    return true;
  } catch (error) {
    toast(error.message);
    try { state = await api(`/api/play/${session.gameId}`); } catch { /* 다음 WebSocket 상태로 복구한다. */ }
    render();
    return false;
  } finally {
    busy = false;
    renderAction();
  }
}

function renderVoteSummary() {
  const tally = Object.keys(state.execution_tally || {}).length
    ? state.execution_tally
    : state.nomination_tally || {};
  const entries = Object.entries(tally);
  const isVoting = ["nomination_vote", "execution_vote"].includes(state.phase);
  $("voteSummary").classList.toggle("hidden", !entries.length || !isVoting);
  const root = $("voteLines"); root.replaceChildren();
  for (const [target, amount] of entries.sort((a, b) => Number(b[1]) - Number(a[1]))) {
    const line = document.createElement("div"); line.className = "vote-line";
    const label = target === "approve" ? "처형 찬성" : target === "reject" ? "처형 반대" : state.players.find((p) => p.id === target)?.name || target;
    const left = document.createElement("span"); left.textContent = label;
    const right = document.createElement("strong"); right.textContent = `${amount}표`;
    line.append(left, right); root.appendChild(line);
  }
}

function renderPrivateInfo() {
  const root = $("privateInfo");
  root.replaceChildren();
  const results = Object.entries(state.me.investigation_results || {});
  if (state.me.role !== "police" || !results.length) {
    root.classList.add("hidden");
    return;
  }
  root.classList.remove("hidden");
  const details = document.createElement("details");
  details.className = "private-info-details";
  details.open = privateInfoExpanded;
  details.addEventListener("toggle", () => { privateInfoExpanded = details.open; });
  const title = document.createElement("summary");
  title.textContent = `개인 조사 기록 · ${results.length}건`;
  details.appendChild(title);
  for (const [id, result] of results) {
    const role = roleNames[result] || (result === "not_mafia" ? "마피아 아님" : result);
    const line = document.createElement("p");
    line.textContent = `${state.players.find((item) => item.id === id)?.name || id}: ${role}`;
    details.appendChild(line);
  }
  root.appendChild(details);
}

function renderVoteWarning() {
  const warning = $("voteWarning");
  const visible = Boolean(state.vote_grace_deadline);
  warning.classList.toggle("hidden", !visible);
  if (!visible) {
    visibleVoteDeadline = null;
    visibleVoteRound = null;
    return;
  }
  if (visibleVoteRound !== state.round || !visibleVoteDeadline) {
    visibleVoteRound = state.round;
    visibleVoteDeadline = state.vote_grace_deadline;
  }
  const seconds = Math.max(0, Math.ceil((new Date(visibleVoteDeadline).getTime() - Date.now()) / 1000));
  $("voteWarningTimer").textContent = seconds > 0
    ? `투표까지 ${seconds}초`
    : "입력 마무리를 기다리고 있습니다";
}

function renderInvestigationResult() {
  if (state.me.role !== "police") return;
  const entries = Object.entries(state.me.investigation_results || {});
  const unseen = entries.find(([id, result]) => !seenInvestigationResults.has(`${id}:${result}`));
  if (!unseen) return;
  const [id, result] = unseen;
  seenInvestigationResults.add(`${id}:${result}`);
  const player = state.players.find((item) => item.id === id);
  const role = roleNames[result] || (result === "not_mafia" ? "마피아가 아닙니다" : result);
  $("investigationTarget").textContent = `${player?.name || "조사 대상"}의 역할은`;
  $("investigationTitle").textContent = `${role}입니다`;
  $("investigationSymbol").textContent = roleSymbols[result] || "◎";
  $("investigationModal").classList.remove("hidden");
}

function showRole(force = false) {
  if (!state?.me) return;
  $("roleTitle").textContent = roleNames[state.me.role] || state.me.role;
  $("roleDescription").textContent = roleDescriptions[state.me.role] || "";
  $("roleObjective").textContent = roleObjectives[state.me.role] || "";
  $("roleSymbol").textContent = roleSymbols[state.me.role] || "?";
  const teammate = $("teammateInfo");
  teammate.classList.toggle("hidden", state.me.role !== "mafia");
  teammate.textContent = state.me.role === "mafia" ? `동료 마피아: ${state.me.teammates.map((item) => item.name).join(", ")}` : "";
  $("confirmRole").classList.toggle("hidden", state.action?.kind !== "role_ack");
  $("closeRole").classList.toggle("hidden", force && state.action?.kind === "role_ack");
  $("roleModal").classList.remove("hidden");
}

function closeRole() {
  if (state?.action?.kind === "role_ack") return;
  $("roleModal").classList.add("hidden");
}

function startCountdown() {
  clearInterval(countdownTimer);
  const update = () => {
    if (!state?.action_deadline || !state?.action?.kind) { $("timerLabel").textContent = ""; return; }
    const seconds = Math.max(0, Math.ceil((new Date(state.action_deadline).getTime() - Date.now()) / 1000));
    const label = `${seconds}초`;
    $("timerLabel").textContent = label;
    renderVoteWarning();
  };
  update(); countdownTimer = setInterval(update, 500);
}

function renderResult() {
  const citizenWon = state.winner === "citizen";
  $("resultTitle").textContent = `${citizenWon ? "시민" : "마피아"} 팀 승리`;
  const myTeam = state.me.role === "mafia" ? "mafia" : "citizen";
  $("resultCopy").textContent = myTeam === state.winner ? "당신의 팀이 승리했습니다." : "이번 게임에서는 상대 팀이 승리했습니다.";
  const root = $("roleReveal"); root.replaceChildren();
  for (const player of state.players) {
    const line = document.createElement("div"); line.className = "reveal-line";
    const name = document.createElement("span"); name.textContent = `${player.name}${player.alive ? " · 생존" : ""}`;
    const role = document.createElement("strong"); role.textContent = roleNames[player.role] || player.role;
    line.append(name, role); root.appendChild(line);
  }
  const timeline = $("debriefTimeline"); timeline.replaceChildren();
  for (const item of state.debrief || []) {
    const line = document.createElement("div"); line.className = "debrief-item";
    const day = document.createElement("span"); day.className = "debrief-day"; day.textContent = `${item.round}일 차 · `;
    line.append(day, document.createTextNode(item.text)); timeline.appendChild(line);
  }
  if (!(state.debrief || []).length) {
    const empty = document.createElement("div"); empty.className = "debrief-item"; empty.textContent = "기록된 주요 사건이 없습니다."; timeline.appendChild(empty);
  }
  $("resultModal").classList.remove("hidden");
}

function goHome() {
  clearSession();
  $("resultModal").classList.add("hidden");
  $("roleModal").classList.add("hidden");
  $("investigationModal").classList.add("hidden");
  $("rulesModal").classList.add("hidden");
  $("voteWarning").classList.add("hidden");
  $("resumeButton").classList.add("hidden");
  showScreen("entry");
  $("playerName").focus();
}

$("playerName").addEventListener("input", () => { $("enterButton").disabled = !$("playerName").value.trim() || busy; });
$("entryForm").addEventListener("submit", enterGame);
$("resumeButton").addEventListener("click", resumeGame);
$("roleButton").addEventListener("click", () => showRole(false));
$("rulesButton").addEventListener("click", () => $("rulesModal").classList.remove("hidden"));
$("logToggle").addEventListener("click", () => setLogOpen(!document.body.classList.contains("log-open")));
$("closeLog").addEventListener("click", () => setLogOpen(false));
$("closeRole").addEventListener("click", closeRole);
$("closeRules").addEventListener("click", () => $("rulesModal").classList.add("hidden"));
$("closeInvestigation").addEventListener("click", () => $("investigationModal").classList.add("hidden"));
$("confirmRole").addEventListener("click", async () => {
  const button = $("confirmRole");
  button.disabled = true;
  try {
    const accepted = await submitAction({ kind: "role_ack" });
    if (accepted) $("roleModal").classList.add("hidden");
  } finally {
    button.disabled = false;
  }
});
$("leaveButton").addEventListener("click", () => { if (confirm("현재 게임에서 나갈까요? 진행 상태는 이 브라우저에서 제거됩니다.")) goHome(); });
$("goHome").addEventListener("click", goHome);
$("playAgain").addEventListener("click", async () => {
  const name = state?.me?.name || lastEnteredName;
  goHome();
  $("playerName").value = name;
  $("enterButton").disabled = !name;
  $("entryForm").requestSubmit();
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && document.body.classList.contains("log-open")) setLogOpen(false);
  if (event.key === "Escape") $("rulesModal").classList.add("hidden");
});

(async () => {
  const saved = loadSession();
  $("resumeButton").classList.toggle("hidden", !saved);
  if (saved) await resumeGame(); else { showScreen("entry"); $("playerName").focus(); }
})();
