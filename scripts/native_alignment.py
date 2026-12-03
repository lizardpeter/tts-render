"""Experimental monotonic word alignment from captured Drama 3 attention.

Input is actual per-frame, selected-head logits restricted to spoken text
tokens. This module does not generate logits or verify that words were spoken.
Frame indices are relative to one generated chunk, not the prompt.
"""
import math

HEADS = ((27, 9), (31, 4), (31, 6), (31, 0), (27, 6), (27, 0))

def align(logits, token_words, words, *, frame_samples, sample_rate,
          chunk_start_sample=0, audio_end_sample=None):
    """Decode a monotone path, allowing stays or advance by one text token.

    logits: [frame][head][spoken-token], finite numbers, already restricted
    to exact target columns. token_words maps each column to a word index.
    frame_samples and sample_rate must be supplied from the actual codec.
    """
    n = len(token_words)
    t = len(logits)
    if not (n and t >= n and words and frame_samples > 0 and sample_rate > 0):
        raise ValueError("insufficient frames or invalid timebase")
    if list(token_words) != sorted(token_words) or set(token_words) != set(range(len(words))):
        raise ValueError("token-to-word mapping must cover every word monotonically")
    if chunk_start_sample < 0:
        raise ValueError("negative chunk offset")
    if audio_end_sample is not None and audio_end_sample <= chunk_start_sample:
        raise ValueError("invalid audio end")
    scores = []
    for frame in logits:
        if not frame:
            raise ValueError("no captured attention heads")
        mean = [0.0] * n
        for row in frame:
            if len(row) != n or not all(math.isfinite(x) for x in row):
                raise ValueError("invalid attention row")
            maximum = max(row)
            prob = [math.exp(x - maximum) for x in row]
            norm = sum(prob)
            for j, p in enumerate(prob):
                mean[j] += p / norm / len(frame)
        scores.append([math.log(max(p, 1e-30)) for p in mean])
    neg = float("-inf")
    prev = [neg] * n
    prev[0] = scores[0][0]
    choices = [bytearray(n) for _ in range(t)]
    for i in range(1, t):
        cur = [neg] * n
        for j in range(max(0, n - (t - i)), min(n, i + 1)):
            stay = prev[j]
            advance = prev[j-1] if j else neg
            if advance > stay:
                choices[i][j] = 1
                cur[j] = advance + scores[i][j]
            else:
                cur[j] = stay + scores[i][j]
        prev = cur
    if not math.isfinite(prev[-1]):
        raise ValueError("no complete monotone alignment")
    path = [0] * t
    j = n - 1
    for i in range(t - 1, -1, -1):
        path[i] = j
        if i:
            j -= choices[i][j]
    if j != 0:
        raise ValueError("path failed to reach the first token")
    spans = []
    for i, word in enumerate(words):
        frames = [k for k, col in enumerate(path) if token_words[col] == i]
        start = chunk_start_sample + frames[0] * frame_samples
        end = chunk_start_sample + (frames[-1] + 1) * frame_samples
        if audio_end_sample is not None:
            end = min(end, audio_end_sample)
        if end <= start:
            raise ValueError("word falls outside generated audio")
        spans.append(dict(text=word, start_sample=start, end_sample=end,
                          start_seconds=start/sample_rate, end_seconds=end/sample_rate))
    return {"schema_version": 1, "alignment_method": "drama3_attention_experimental",
            "sample_rate": sample_rate, "frame_samples": frame_samples,
            "resolution_ms": 1000*frame_samples/sample_rate,
            "chunk_start_sample": chunk_start_sample, "words": spans,
            "warning": "Monotone alignment assumes all transcript words were spoken; verify independently."}
