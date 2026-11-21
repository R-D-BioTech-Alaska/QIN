"""Checkpoint-native Qwen byte BPE tokenization; model weights are never read.

The GGUF vocabulary, merge ranks, special token types and chat template are
the authority. Text encoding never adds BOS/EOS or chat framing implicitly.
"""
from __future__ import annotations

from pathlib import Path
from functools import lru_cache
import heapq
import json
import re
import struct


class GGUFTokenizerError(ValueError):
    pass


_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i",
            6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
_MAX_METADATA_BYTES = 256 * 1024 * 1024


def read_tokenizer_metadata(path):
    """Read bounded tokenizer metadata only, stopping before tensor records."""
    checkpoint = Path(path)
    size = checkpoint.stat().st_size
    metadata = {}
    with checkpoint.open("rb") as handle:
        def read(count):
            if (count < 0 or count > _MAX_METADATA_BYTES
                    or handle.tell() + count > min(size, _MAX_METADATA_BYTES)):
                raise GGUFTokenizerError("GGUF tokenizer metadata exceeds bounds")
            value = handle.read(count)
            if len(value) != count:
                raise GGUFTokenizerError("truncated GGUF tokenizer metadata")
            return value

        def scalar(kind):
            fmt = _SCALARS.get(kind)
            if fmt is None:
                raise GGUFTokenizerError("unsupported GGUF scalar metadata type")
            return struct.unpack("<" + fmt, read(struct.calcsize("<" + fmt)))[0]

        def string(keep=True):
            count = scalar(10)
            if count > 16 * 1024 * 1024:
                raise GGUFTokenizerError("GGUF tokenizer string exceeds bounds")
            value = read(count)
            if keep:
                try:
                    return value.decode("utf-8", "strict")
                except UnicodeDecodeError as exc:
                    raise GGUFTokenizerError("invalid UTF-8 tokenizer metadata") from exc
            return None

        def value(kind, keep):
            if kind == 8:
                return string(keep)
            if kind == 9:
                subtype, count = scalar(4), scalar(10)
                if count > 1_000_000 or subtype == 9:
                    raise GGUFTokenizerError("unsupported GGUF metadata array")
                if not keep and subtype in _SCALARS:
                    read(count * struct.calcsize("<" + _SCALARS[subtype]))
                    return None
                if subtype not in _SCALARS and subtype != 8:
                    raise GGUFTokenizerError("unsupported GGUF array element type")
                if keep:
                    return [value(subtype, True) for _ in range(count)]
                for _ in range(count):
                    value(subtype, False)
                return None
            result = scalar(kind)
            return result if keep else None

        if read(4) != b"GGUF":
            raise GGUFTokenizerError("checkpoint is not GGUF")
        version, tensors, fields = scalar(4), scalar(10), scalar(10)
        if version not in (2, 3) or tensors > 100_000 or fields > 100_000:
            raise GGUFTokenizerError("unsupported GGUF header")
        for _ in range(fields):
            key, kind = string(), scalar(4)
            keep = (key.startswith("tokenizer.") and key != "tokenizer.ggml.scores")
            keep |= key == "general.architecture"
            keep |= key.startswith("qwen35.") and ("rope" in key or "norm" in key)
            item = value(kind, keep)
            if keep:
                metadata[key] = item
        metadata["_metadata_end"] = handle.tell()
    return metadata


# qwen35 includes Unicode combining marks in words. The Qwen2 expression
# differs here and must not silently replace this one. Source contract:
# llama.cpp 46eb1742/src/llama-vocab.cpp, LLAMA_VOCAB_PRE_TYPE_QWEN35.
QWEN35_PRETOKEN_PATTERN = (
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def _byte_alphabet():
    """Return GPT-2's reversible 256-byte alphabet in byte-value order."""
    ordinary = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    values = ordinary[:]
    chars = ordinary[:]
    for byte in range(256):
        if byte not in ordinary:
            values.append(byte)
            chars.append(256 + len(chars) - len(ordinary))
    table = dict(zip(values, map(chr, chars)))
    return tuple(table[byte] for byte in range(256))


_BYTE_ENCODE = _byte_alphabet()
_BYTE_DECODE = {char: byte for byte, char in enumerate(_BYTE_ENCODE)}


class Qwen35GGUFTokenizer:
    """Exact merge-ranked byte BPE using the selected checkpoint's metadata.

    ``parse_special=False`` treats control markers as ordinary text while
    retaining user-defined tokens, matching llama.cpp's tokenizer contract.
    ``add_special=False`` never inserts BOS/EOS. Chat framing is explicit.
    """

    def __init__(self, checkpoint=None, *, metadata=None):
        try:
            import regex
        except ImportError as exc:
            raise GGUFTokenizerError("native Qwen tokenization requires the regex package") from exc
        if metadata is not None and checkpoint is not None:
            raise GGUFTokenizerError("provide checkpoint or metadata, not both")
        if metadata is None:
            if checkpoint is None:
                from .qwen35_checkpoint import STAGING_ROOT, EXPECTED_BLOB_DIGESTS
                checkpoint = STAGING_ROOT / ("sha256-" + EXPECTED_BLOB_DIGESTS[0])
            metadata = read_tokenizer_metadata(checkpoint)
        self.metadata = dict(metadata)
        if (self.metadata.get("tokenizer.ggml.model") != "gpt2"
                or self.metadata.get("tokenizer.ggml.pre") != "qwen35"):
            raise GGUFTokenizerError("expected the selected qwen35 GPT-2-byte tokenizer")
        tokens = self.metadata.get("tokenizer.ggml.tokens")
        kinds = self.metadata.get("tokenizer.ggml.token_type")
        merges = self.metadata.get("tokenizer.ggml.merges")
        if (not isinstance(tokens, (list, tuple)) or not 256 <= len(tokens) <= 1_000_000
                or not isinstance(kinds, (list, tuple)) or len(kinds) != len(tokens)
                or not isinstance(merges, (list, tuple))):
            raise GGUFTokenizerError("missing or inconsistent GGUF tokenizer tables")
        if any(not isinstance(t, str) or not t for t in tokens):
            raise GGUFTokenizerError("invalid GGUF vocabulary token")
        if any(type(kind) is not int or kind not in (1, 2, 3, 4, 5, 6) for kind in kinds):
            raise GGUFTokenizerError("unsupported GGUF token type")
        self.tokens = tuple(tokens)
        self.token_types = tuple(kinds)
        self.vocab_size = len(tokens)
        self.token_to_id = {text: i for i, text in enumerate(tokens)}
        if len(self.token_to_id) != self.vocab_size:
            raise GGUFTokenizerError("duplicate GGUF vocabulary strings")
        self._normal_ids = {text: i for i, (text, kind) in enumerate(zip(tokens, kinds))
                            if kind in (1, 6)}
        if any(char not in self._normal_ids for char in _BYTE_ENCODE):
            raise GGUFTokenizerError("GGUF vocabulary lacks byte fallback tokens")
        self._ranks = {}
        for rank, merge in enumerate(merges):
            if not isinstance(merge, str) or merge.count(" ") != 1:
                raise GGUFTokenizerError("invalid GGUF BPE merge pair")
            pair = tuple(merge.split(" "))
            if not all(pair) or pair in self._ranks:
                raise GGUFTokenizerError("duplicate or empty GGUF BPE merge pair")
            if pair[0] + pair[1] not in self._normal_ids:
                raise GGUFTokenizerError("BPE merge result absent from normal vocabulary")
            self._ranks[pair] = rank
        self._pattern = regex.compile(QWEN35_PRETOKEN_PATTERN)
        self.special_ids = {text: i for i, (text, kind) in enumerate(zip(tokens, kinds))
                            if kind in (2, 3, 4)}
        self._special_patterns = {}
        for parse_special in (False, True):
            names = [text for text, i in self.special_ids.items()
                     if parse_special or self.token_types[i] == 4]
            self._special_patterns[parse_special] = (
                re.compile("|".join(re.escape(t) for t in sorted(names, key=lambda x: (-len(x), x))))
                if names else None)
        self.bos_token_id = self._metadata_id("tokenizer.ggml.bos_token_id")
        self.eos_token_id = self._metadata_id("tokenizer.ggml.eos_token_id")
        stops = {self.eos_token_id, self.special_ids.get("<|endoftext|>"),
                 self.special_ids.get("<|im_end|>")}
        self.stop_token_ids = frozenset(i for i in stops if i is not None)
        self.chat_template = self.metadata.get("tokenizer.chat_template")
        self._chat_renderer = None
        self._bpe_cached = lru_cache(maxsize=8192)(self._bpe)

    def _metadata_id(self, name):
        token_id = self.metadata.get(name)
        if token_id is not None and (type(token_id) is not int or not 0 <= token_id < self.vocab_size):
            raise GGUFTokenizerError("invalid tokenizer special ID: " + name)
        return token_id

    def _bpe(self, word):
        """Merge the smallest available rank, with stable leftmost tie order."""
        symbols = list(word)
        length = len(symbols)
        if not length:
            return ()
        previous = list(range(-1, length - 1))
        following = list(range(1, length)) + [-1]
        versions = [0] * length
        heap = []

        def queue(left):
            if left < 0 or not symbols[left]:
                return
            right = following[left]
            if right < 0:
                return
            rank = self._ranks.get((symbols[left], symbols[right]))
            if rank is not None:
                heapq.heappush(heap, (rank, left, right, versions[left], versions[right]))

        for index in range(length - 1):
            queue(index)
        while heap:
            _, left, right, lv, rv = heapq.heappop(heap)
            if (versions[left] != lv or versions[right] != rv or not symbols[left]
                    or not symbols[right] or following[left] != right):
                continue
            symbols[left] += symbols[right]
            symbols[right] = ""
            versions[left] += 1
            versions[right] += 1
            following[left] = following[right]
            if following[right] >= 0:
                previous[following[right]] = left
            queue(previous[left])
            queue(left)
        result = []
        index = 0
        while index >= 0:
            symbol = symbols[index]
            token_id = self._normal_ids.get(symbol)
            if token_id is None:
                raise GGUFTokenizerError("BPE emitted a token absent from the checkpoint")
            result.append(token_id)
            index = following[index]
        return tuple(result)

    def _ordinary(self, text):
        output = []
        end = 0
        for match in self._pattern.finditer(text):
            if match.start() != end:
                raise GGUFTokenizerError("Qwen pretokenization left unmatched input")
            word = "".join(_BYTE_ENCODE[b] for b in match.group().encode("utf-8", "strict"))
            output.extend(self._bpe_cached(word))
            end = match.end()
        if end != len(text):
            raise GGUFTokenizerError("Qwen pretokenization left trailing input")
        return output

    def encode(self, text, *, add_special=False, parse_special=False):
        if not isinstance(text, str):
            raise GGUFTokenizerError("tokenizer input must be text")
        if type(add_special) is not bool or type(parse_special) is not bool:
            raise GGUFTokenizerError("tokenizer special-token flags must be boolean")
        output = []
        pattern = self._special_patterns[parse_special]
        end = 0
        if pattern is not None:
            for match in pattern.finditer(text):
                output.extend(self._ordinary(text[end:match.start()]))
                output.append(self.special_ids[match.group()])
                end = match.end()
        output.extend(self._ordinary(text[end:]))
        if add_special:
            if self.metadata.get("tokenizer.ggml.add_bos_token", False):
                if self.bos_token_id is None:
                    raise GGUFTokenizerError("checkpoint requests missing BOS token")
                output.insert(0, self.bos_token_id)
            if self.metadata.get("tokenizer.ggml.add_eos_token", False):
                if self.eos_token_id is None:
                    raise GGUFTokenizerError("checkpoint requests missing EOS token")
                output.append(self.eos_token_id)
        return output

    def token_bytes(self, token_id, *, skip_special=False):
        if type(token_id) is not int or not 0 <= token_id < self.vocab_size:
            raise GGUFTokenizerError("token ID outside checkpoint vocabulary")
        text, kind = self.tokens[token_id], self.token_types[token_id]
        if kind not in (1, 6):
            return b"" if skip_special else text.encode("utf-8")
        try:
            return bytes(_BYTE_DECODE[char] for char in text)
        except KeyError as exc:
            raise GGUFTokenizerError("non-byte character in normal GGUF token") from exc

    def decode_bytes(self, token_ids, *, skip_special=False):
        return b"".join(self.token_bytes(i, skip_special=skip_special) for i in token_ids)

    def decode(self, token_ids, *, skip_special=False, errors="replace"):
        # Decode after joining: a UTF-8 character can span several tokens.
        return self.decode_bytes(token_ids, skip_special=skip_special).decode("utf-8", errors)

    def chat_prompt(self, messages, *, add_generation_prompt=True, enable_thinking=False,
                    reasoning_effort=None, preserve_thinking=True):
        """Render the checkpoint's unmodified template for text-only messages."""
        if not isinstance(messages, (tuple, list)) or not messages:
            raise GGUFTokenizerError("chat requires a nonempty message list")
        clean = []
        for message in messages:
            if (not isinstance(message, dict)
                    or message.get("role") not in ("system", "user", "assistant")
                    or not isinstance(message.get("content"), str)):
                raise GGUFTokenizerError("native chat currently supports system/user/assistant text messages")
            if message.get("tool_calls"):
                raise GGUFTokenizerError("native chat tool-call formatting is not enabled")
            item = {"role": message["role"], "content": message["content"]}
            if "reasoning_content" in message:
                if not isinstance(message["reasoning_content"], str):
                    raise GGUFTokenizerError("assistant reasoning_content must be text")
                item["reasoning_content"] = message["reasoning_content"]
            clean.append(item)
        if type(add_generation_prompt) is not bool or type(enable_thinking) is not bool:
            raise GGUFTokenizerError("chat generation/thinking flags must be boolean")
        if reasoning_effort is not None and reasoning_effort not in ("xhigh", "medium", "low"):
            raise GGUFTokenizerError("unsupported checkpoint reasoning effort")
        if not isinstance(self.chat_template, str) or not self.chat_template:
            raise GGUFTokenizerError("checkpoint has no chat template")
        if self._chat_renderer is None:
            try:
                from jinja2.sandbox import ImmutableSandboxedEnvironment
            except ImportError as exc:
                raise GGUFTokenizerError("native chat templates require jinja2") from exc
            env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                                extensions=["jinja2.ext.loopcontrols"])
            env.filters["tojson"] = lambda obj, **kwargs: json.dumps(obj, ensure_ascii=False, **kwargs)
            def fail(message):
                raise GGUFTokenizerError(str(message))
            env.globals["raise_exception"] = fail
            self._chat_renderer = env.from_string(self.chat_template)
        options = dict(messages=clean, add_generation_prompt=add_generation_prompt,
                       enable_thinking=enable_thinking, preserve_thinking=preserve_thinking,
                       tools=None, add_vision_id=False)
        if reasoning_effort is not None:
            options["reasoning_effort"] = reasoning_effort
        return self._chat_renderer.render(**options)

    def chat_tokens(self, messages, **options):
        return self.encode(self.chat_prompt(messages, **options), add_special=False, parse_special=True)
