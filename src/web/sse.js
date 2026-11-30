'use strict';
async function readStream(response, onFrame) {
    if (!response.body) throw new Error('응답 스트림을 받을 수 없습니다.');
    const reader = response.body.getReader(), decoder = new TextDecoder();
    let pending = '';
    try {
        while (true) {
            const {value, done} = await reader.read();
            pending += decoder.decode(value, {stream:!done});
            const frames = pending.split(/\r?\n\r?\n/);
            pending = frames.pop();
            if (done && pending.trim()) frames.push(pending);
            for (const frame of frames) {
                const data = frame.split(/\r?\n/).filter(l => l.startsWith('data:')).map(l => l.slice(5).trimStart()).join('\n');
                if (data === '[DONE]') return;
                if (data) onFrame(JSON.parse(data));
            }
            if (done) throw new Error('응답이 완료되기 전에 연결이 끝났습니다.');
        }
    } finally { reader.releaseLock(); }
}
