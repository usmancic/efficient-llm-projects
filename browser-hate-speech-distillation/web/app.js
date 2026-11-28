/* Shared runtime: BERT WordPiece tokenizer + ONNX Runtime Web loader (int8 ONNX models fetched as static files). */
(function () {
  const isPunct = ch => { const c = ch.codePointAt(0); return (c >= 33 && c <= 47) || (c >= 58 && c <= 64) || (c >= 91 && c <= 96) || (c >= 123 && c <= 126) || /\p{P}/u.test(ch); };
  const isCJK = c => (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0x3400 && c <= 0x4DBF) || (c >= 0x20000 && c <= 0x2A6DF) || (c >= 0x2A700 && c <= 0x2B73F) || (c >= 0x2B740 && c <= 0x2B81F) || (c >= 0x2B820 && c <= 0x2CEAF) || (c >= 0xF900 && c <= 0xFAFF) || (c >= 0x2F800 && c <= 0x2FA1F);
  class WordPiece {
    constructor(vocabText) {
      this.vocab = new Map();
      vocabText.split('\n').forEach((t, i) => { if (t.length) this.vocab.set(t, i); });
      this.unk = this.vocab.get('[UNK]'); this.cls = this.vocab.get('[CLS]'); this.sep = this.vocab.get('[SEP]'); this.pad = this.vocab.get('[PAD]') || 0;
    }
    basic(text) {
      let t = '';
      for (const ch of text) {
        const c = ch.codePointAt(0);
        if (c === 0 || c === 0xfffd) continue;
        if (/\s/.test(ch)) { t += ' '; continue; }
        if (/\p{C}/u.test(ch)) continue;
        t += isCJK(c) ? ` ${ch} ` : ch;
      }
      t = t.toLowerCase().normalize('NFD').replace(/\p{Mn}/gu, '');
      const out = [];
      for (const w of t.split(' ')) {
        if (!w) continue;
        let cur = '';
        for (const ch of w) {
          if (isPunct(ch)) { if (cur) out.push(cur); out.push(ch); cur = ''; }
          else cur += ch;
        }
        if (cur) out.push(cur);
      }
      return out;
    }
    wordpiece(word) {
      if (word.length > 100) return [this.unk];
      const ids = []; let start = 0;
      while (start < word.length) {
        let end = word.length, found = null;
        while (start < end) {
          const sub = (start > 0 ? '##' : '') + word.slice(start, end);
          if (this.vocab.has(sub)) { found = this.vocab.get(sub); break; }
          end--;
        }
        if (found === null) return [this.unk];
        ids.push(found); start = end;
      }
      return ids;
    }
    encode(text, maxLen = 128) {
      let ids = [];
      for (const w of this.basic(text)) ids.push(...this.wordpiece(w));
      ids = [this.cls, ...ids.slice(0, maxLen - 2), this.sep];
      return ids;
    }
  }
  async function session(prefix) {
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmPaths = new URL('./', location.href).href;
    const buf = new Uint8Array(await (await fetch(`${prefix}.onnx`)).arrayBuffer());
    return ort.InferenceSession.create(buf, { executionProviders: ['wasm'] });
  }
  function feeds(ids) {
    const L = ids.length;
    const big = a => BigInt64Array.from(a, x => BigInt(x));
    return {
      input_ids: new ort.Tensor('int64', big(ids), [1, L]),
      attention_mask: new ort.Tensor('int64', big(ids.map(() => 1)), [1, L]),
      token_type_ids: new ort.Tensor('int64', big(ids.map(() => 0)), [1, L]),
    };
  }
  window.Runtime = { WordPiece, session, feeds };
})();
