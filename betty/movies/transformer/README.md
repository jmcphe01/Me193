# Betty: the transformer movie

`transformer.mp4` is a 2:03 video (123.5 s, 1920x1080 H.264, no audio). It is made to be narrated live
and explains the transformer inside Betty's LLM, Qwen2.5-1.5B-Instruct running on the Uno Q, by following two
questions: "how are you?" and "what's the weather?". It has the same steady paper-cutout style as
`../system_overview` and reuses that script's drawing helpers.

```bash
cd betty/movies/transformer
python3 make_transformer.py                # writes transformer.mp4 (~1.5 min on 8 cores)
python3 make_transformer.py --still 40.0   # one PNG of the frame at 40.0 s
```

It needs the same tools as `../system_overview`: Pillow, numpy, fontTools and ffmpeg.

## What's real and what's illustrative

- **Real:** the model numbers come from Qwen2.5-1.5B-Instruct's `config.json` and model card: 1.54 B parameters,
  28 layers, 1,536-wide hidden size, 12 query heads sharing 2 key/value heads, an 8,960-wide SiLU-gated
  feed-forward, a 151,936-token vocabulary, RoPE and RMSNorm.
- **Real:** the Betty details come from her code: 1.29 GB peak RAM, ~1.5 tokens/s, the prompt with its 12 examples,
  the GBNF grammar, temperature 0, and `guard.py` refusing "weather" before the LLM runs.
- **Illustrative, and labelled on screen:** the exact token splits, the attention arc widths, and the probability bars.

## Scenes and a narration you can read

About 300 words, which is roughly 2 minutes at a relaxed pace. The timestamps are where each scene starts.

**0:00, title.** This is Betty's brain: a transformer language model called Qwen2.5-1.5B. It's the same kind
of model as the big chatbots, just small enough to run on the Arduino Uno Q inside a plushie. Let's follow
two questions through it: "how are you?" and "what's the weather?"

**0:06, the model in numbers.** The model is 1.54 billion numbers learned in training, arranged in 28 layers.
It has exactly one job: look at the text so far and guess the next token.

**0:15, what it reads.** It never hears the kid. It reads text: a system prompt that says who Betty is, what she
can do, and twelve examples, followed by the kid's words.

**0:26, tokens.** First the text is cut into tokens, small pieces of words, and each piece becomes a number.

**0:34, vectors.** Each token number picks a row in an embedding table: a list of 1,536 numbers that captures
its meaning. Its position in the text is mixed in too.

**0:44, attention.** In attention, every token asks a question (its query), compares it with what the earlier tokens
offer (their keys), and blends in the useful ones (their values). Twelve heads do this at once, each looking for
different patterns.

**0:59, layers.** A feed-forward network then refines each token's vector, and the whole layer repeats 28 times.

**1:10, picking a token.** The last vector gets a score for every possible next token. Betty's grammar blocks anything
that isn't legal JSON, and she always takes the top legal token. Then she does it again, one token at a time,
about 1.5 tokens per second.

**1:24, "how are you?"** The prompt has this exact example, so the most likely answer is "I'm great! I love
talking with you." She doesn't feel great; she predicts what a cheerful unicorn would say.

**1:33, "what's the weather?"** This one never reaches the transformer. A simple rule in guard.py knows weather is
something she can't do, and she refuses right away.

**1:43, and if the LLM had to answer?** The model has no internet and no weather sensor. Its prompt and grammar give it
a "refuse" option, so it says what it can't do instead of making up a forecast.

**1:56, outro.** Text, tokens, vectors, attention, a guess, repeat. All of it runs inside a unicorn.
