'use strict';

const el = id => document.getElementById(id);
const legacyKey = 'rabi-ninfer-chat-v1';
let chats = [], active, database, model, request;
let attachments = [];
const accepted = new Set(['image/png', 'image/jpeg', 'image/webp']);

function status(text, error = false) {
    el('status').textContent = text;
    el('status').classList.toggle('error', error);
}
function headers() {
    const key = el('key').value.trim();
    return key ? {'Content-Type':'application/json', Authorization:'Bearer ' + key} : {'Content-Type':'application/json'};
}
function fresh() {
    return {id: crypto.randomUUID(), created: Date.now(), title:'새 대화', system:'', messages:[]};
}
function storageResult(req) {
    return new Promise((resolve, reject) => {
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => reject(req.error);
    });
}
async function restore() {
    let legacy = [];
    try {
        const saved = JSON.parse(localStorage.getItem(legacyKey) || '[]');
        if (Array.isArray(saved)) legacy = saved;
    } catch {}
    const records = new Map(legacy.filter(c => Array.isArray(c?.messages)).map(c => [c.id, c]));
    try {
        const open = indexedDB.open('rabi-ninfer-web-chat', 1);
        open.onupgradeneeded = () => open.result.createObjectStore('chats', {keyPath:'id'});
        database = await storageResult(open);
        const saved = await storageResult(database.transaction('chats').objectStore('chats').getAll());
        for (const c of saved.sort((a,b) => (a.created || 0) - (b.created || 0))) records.set(c.id, c);
    } catch { database = null; }
    chats = [...records.values()];
    if (!chats.length) chats.push(fresh());
    active = chats.at(-1);
}
async function save(chat) {
    try {
        if (database) {
            const tx = database.transaction('chats', 'readwrite');
            const done = new Promise((resolve, reject) => {
                tx.oncomplete = resolve;
                tx.onabort = () => reject(tx.error);
            });
            tx.objectStore('chats').put(chat);
            await done;
        } else {
            localStorage.setItem(legacyKey, JSON.stringify(chats));
        }
    } catch { status('브라우저에 대화를 저장하지 못했습니다. 이 탭에서는 계속 사용할 수 있습니다.', true); }
}

function imageElement(src, alt) {
    const img = document.createElement('img');
    img.src = src;
    img.alt = alt || '첨부 이미지';
    return img;
}
function showReason(view, text) {
    if (!text) return;
    if (!view.reason) {
        const detail = document.createElement('details'), summary = document.createElement('summary');
        summary.textContent = '생각 과정';
        view.reason = document.createElement('pre');
        detail.append(summary, view.reason);
        view.box.append(detail);
    }
    view.reason.textContent = text;
}
function addMessage(message) {
    const box = document.createElement('section'), role = document.createElement('div'), content = document.createElement('div');
    box.className = 'message ' + message.role;
    role.className = 'role';
    role.textContent = message.role === 'user' ? '나' : '모델';
    if (message.role === 'assistant' && Number.isFinite(message.tokensPerSecond)) {
        const speed = document.createElement('span');
        speed.className = 'speed';
        speed.textContent = message.tokensPerSecond.toFixed(1) + ' tok/s';
        role.append(speed);
    }
    content.className = 'content';
    content.textContent = message.content;
    box.append(role, content);
    for (const image of message.images || []) box.append(imageElement(image.url, image.name));
    const view = {box, content, reason:null};
    showReason(view, message.reasoning);
    el('messages').append(box);
    return view;
}
function renderSide() {
    el('chats').replaceChildren();
    for (const c of [...chats].reverse()) {
        const b = document.createElement('button');
        b.textContent = c.title;
        b.disabled = !!request;
        b.classList.toggle('active', active === c);
        b.onclick = () => select(c);
        el('chats').append(b);
    }
}
function render() {
    el('messages').replaceChildren();
    el('system').value = active.system || '';
    for (const m of active.messages) addMessage(m);
    if (!active.messages.length) {
        const welcome = document.createElement('p');
        welcome.id = 'welcome';
        welcome.textContent = '메시지를 입력해 대화를 시작하세요.';
        el('messages').append(welcome);
    }
    renderSide();
    el('messages').scrollTop = el('messages').scrollHeight;
}
function select(chat) {
    if (request || !chat) return;
    active = chat;
    el('prompt').value = '';
    clearAttachments();
    render();
}
function updateControls() {
    el('send').disabled = !model || !!request;
    el('stop').hidden = !request;
    for (const id of ['files','prompt','system','new','newTop','retry','key']) el(id).disabled = !!request;
    el('imageControl').hidden = !model?.capabilities?.vision;
    renderSide();
}
function renderAttachments() {
    el('attachments').replaceChildren();
    for (const item of attachments) {
        const box = document.createElement('div'), name = document.createElement('span'), remove = document.createElement('button');
        box.className = 'attachment';
        name.textContent = item.file.name;
        remove.textContent = '제거';
        remove.disabled = !!request;
        remove.onclick = () => {
            URL.revokeObjectURL(item.preview);
            attachments = attachments.filter(a => a !== item);
            renderAttachments();
        };
        box.append(imageElement(item.preview, item.file.name), name, remove);
        el('attachments').append(box);
    }
}
function clearAttachments() {
    for (const item of attachments) URL.revokeObjectURL(item.preview);
    attachments = [];
    el('files').value = '';
    renderAttachments();
}
el('files').onchange = () => {
    for (const file of el('files').files) {
        if (!accepted.has(file.type)) {
            status('PNG, JPEG, WebP 사진을 선택하세요.', true);
            continue;
        }
        attachments.push({file, preview:URL.createObjectURL(file)});
    }
    el('files').value = '';
    renderAttachments();
};
async function connect() {
    model = null;
    updateControls();
    try {
        const r = await fetch('/v1/models', {headers:headers(), cache:'no-store'});
        if (!r.ok) throw new Error('HTTP ' + r.status);
        const catalog = (await r.json()).data?.[0];
        if (!catalog?.id) throw new Error('사용 가능한 모델이 없습니다.');
        model = catalog;
        el('info').textContent = model.id + ' · 실행 컨텍스트 ' + model.max_model_len.toLocaleString() + ' 토큰';
        el('maxTokens').max = Math.min(131072, model.max_model_len - 1);
        if (el('maxTokens').value) el('maxTokens').value = Math.min(Number(el('maxTokens').value), Number(el('maxTokens').max));
        status('준비 완료');
    } catch (e) { el('info').textContent = '연결할 수 없습니다'; status(e.message + ' · 연결과 API 키를 확인하세요.', true); }
    updateControls();
}
function readImage({file}) {
    return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve({name:file.name, url:reader.result});
        reader.onerror = () => reject(new Error(file.name + ' 파일을 읽을 수 없습니다.'));
        reader.readAsDataURL(file);
    });
}
function apiMessage(m) {
    if (m.images?.length) {
        const content = m.images.map(image => ({type:'image_url', image_url:{url:image.url}}));
        if (m.content) content.push({type:'text', text:m.content});
        return {role:m.role, content};
    }
    const result = {role:m.role, content:m.content};
    if (m.role === 'assistant' && m.reasoning) result.reasoning_content = m.reasoning;
    return result;
}
async function send() {
    const text = el('prompt').value.trim();
    if ((!text && !attachments.length) || !model || request) return;
    if (!el('maxTokens').reportValidity() || !el('temperature').reportValidity()) return;
    request = new AbortController();
    const signal = request.signal, chat = active, answer = {role:'assistant', content:'', reasoning:''};
    const started = performance.now();
    let user, view, usage, finished = false;
    updateControls();
    renderAttachments();
    status('입력을 읽고 있습니다…');
    try {
        const images = await Promise.all(attachments.map(readImage));
        signal.throwIfAborted();
        user = {role:'user', content:text, images};
        const messages = [...chat.messages, user].map(apiMessage);
        const system = el('system').value;
        if (system) messages.unshift({role:'system', content:system});
        el('welcome')?.remove();
        addMessage(user);
        view = addMessage(answer);
        const response = await fetch('/v1/chat/completions', {
            method:'POST', headers:headers(), signal,
            body:JSON.stringify({model:model.id, messages, stream:true, stream_options:{include_usage:true},
                max_tokens:el('maxTokens').value ? Number(el('maxTokens').value) : undefined, temperature:Number(el('temperature').value),
                reasoning_effort:el('thinking').value})
        });
        if (!response.ok) {
            const raw = await response.text();
            let detail = raw;
            try { detail = JSON.parse(raw).error?.message || raw; } catch {}
            throw new Error('HTTP ' + response.status + ' · ' + detail);
        }
        await readStream(response, part => {
            if (part.error) throw new Error(part.error.message);
            if (part.usage) usage = part.usage;
            const rate = part.timings?.predicted_per_second;
            if (Number.isFinite(rate) && rate > 0) answer.tokensPerSecond = rate;
            const choice = part.choices?.[0];
            if (choice?.finish_reason) finished = true;
            const delta = choice?.delta;
            if (!delta || (!delta.content && !delta.reasoning_content && !delta.reasoning && !part.timings)) return;
            answer.content += delta.content || '';
            answer.reasoning += delta.reasoning_content || delta.reasoning || '';
            view.content.textContent = answer.content;
            showReason(view, answer.reasoning);
            el('messages').scrollTop = el('messages').scrollHeight;
            status(answer.tokensPerSecond ? '응답 생성 중 · ' + answer.tokensPerSecond.toFixed(1) + ' tok/s' : '응답 생성 중…');
        });
        if (!finished) throw new Error('완료 사유가 없는 응답을 받았습니다.');
        status('완료 · ' + ((performance.now() - started) / 1000).toFixed(2) + '초' +
            (usage ? ' · 입력 ' + usage.prompt_tokens + ' / 출력 ' + usage.completion_tokens + ' 토큰' : '') +
            (answer.tokensPerSecond ? ' · ' + answer.tokensPerSecond.toFixed(1) + ' tok/s' : ''));
    } catch (e) {
        status(e.name === 'AbortError' ? '생성을 중지했습니다.' : e.message, e.name !== 'AbortError');
    } finally {
        if (user && (finished || answer.content || answer.reasoning)) {
            chat.system = el('system').value;
            if (!chat.messages.length) chat.title = (user.content || user.images[0]?.name || '새 대화').slice(0,34);
            chat.messages.push(user, answer);
            clearAttachments();
            el('prompt').value = '';
            await save(chat);
        } else {
            // Keep the prompt and selected files available for retry.
            chat.system = el('system').value;
        }
        request = null;
        render();
        renderAttachments();
        updateControls();
        el('prompt').focus();
    }
}
async function start() {
    await restore();
    el('newTop').onclick = el('new').onclick = () => {
        const chat = fresh(); chats.push(chat); select(chat); el('prompt').focus();
    };
    el('send').onclick = send;
    el('stop').onclick = () => request?.abort();
    el('retry').onclick = connect;
    el('prompt').onkeydown = e => {
        if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); }
    };
    render();
    await connect();
}
start().catch(e => status(e.message, true));
