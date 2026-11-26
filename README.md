# Transformers.js: Whisper word timestamps leak GPU memory on WebGPU

A one-page reproduction of [huggingface/transformers.js#1739](https://github.com/huggingface/transformers.js/issues/1739), still present in 4.3.2, with a narrow workaround. A broader fix is proposed in [huggingface/transformers.js#1755](https://github.com/huggingface/transformers.js/pull/1755).

With `return_timestamps: 'word'` on WebGPU, every call to the Whisper pipeline leaves its decoder's key-value cache in GPU memory, so memory grows with the audio transcribed until the GPU runs out. Without word timestamps, or with the workaround below, memory stays flat.

## Run it

The page is plain HTML that loads Transformers.js 4.3.2 from jsDelivr. Serve the folder from localhost (a `file://` page has no Cache API), for example:

```sh
npx serve .
# or
python -m http.server 8000
```

Then, in Chrome with WebGPU:

1. Open the page and click **Use the example clip**, which loads [example.flac](example.flac) and repeats it 18 times (8.5 minutes). Or pick your own audio file: a few minutes of speech is enough, or a short clip repeated.
2. Open Chrome's Task Manager (Shift+Esc), right-click the table to add the **GPU memory** column, and watch the **GPU Process** row.
3. Click **Run**. The page transcribes the audio in 30-second windows and logs each one.
4. Run again in a new tab with **Apply the workaround** ticked, or with **Word timestamps** unticked.

The first run downloads Whisper base fp16 (about 149 MB, pinned to commit `608c49e`) from Hugging Face, and the ONNX Runtime files from jsDelivr.

## What it shows

Tested with Transformers.js 4.3.2 (onnxruntime-web 1.31.0-dev.20260914-8d85527a0), Chrome 158 on Windows 10, NVIDIA GeForce GTX 1650 (4 GB), with the example clip (512 s, 18 windows). The figures are the dedicated GPU memory of Chrome's GPU process, from Windows' per-process GPU counters, after the first and the last window:

| Run | After window 1 | After window 18 | Time |
| --- | ---: | ---: | ---: |
| Word timestamps | 733 MB | 2454 MB | 108.7 s |
| Word timestamps, workaround applied | 624 MB | 580 MB | 108.2 s |

With word timestamps, memory grows by about 100 MB with every 30-second window. The workaround keeps it flat and costs no time. Without word timestamps memory also stays flat (558 MB after 17 windows, in an earlier test with a different 56-second clip repeated 9 times).

## Example clip

[example.flac](example.flac) is utterance `5639-40744-0031` of LibriSpeech test-clean (Panayotov, Chen, Povey and Khudanpur, "Librispeech: an ASR corpus based on public domain audio books", ICASSP 2015), unchanged, from [`openslr/librispeech_asr`](https://huggingface.co/datasets/openslr/librispeech_asr) at revision `71cacbf`. LibriSpeech is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); the rest of this repository is under the MIT license.

## Cause

1. For word timestamps, `WhisperForConditionalGeneration.generate` sets `generation_config.return_dict_in_generate = true` itself (`src/models/whisper/modeling_whisper.js`), because it needs the cross-attentions.
2. `PreTrainedModel.generate` (`src/models/modeling_utils.js`) disposes the key-value cache only when nobody needs it:
   ```js
   const keepCacheAlive = 'past_key_values' in kwargs || generation_config.return_dict_in_generate;
   if (!keepCacheAlive) {
       await past_key_values.dispose();
   }
   ```
   So the cache is kept and returned as `outputs.past_key_values`.
3. `_generate_with_seek` reads `outputs.sequences` and the attentions from each call, but never `past_key_values`, and drops it without disposing it. Nothing in the pipeline reads it either. On WebGPU those tensors are GPU buffers, so each call leaves its cache allocated.

## Workaround

Dispose the returned cache after each `generate` call, by wrapping `generate` on Whisper's parent class, where the seek loop's `super.generate` finds it:

```js
const parent = Object.getPrototypeOf(Object.getPrototypeOf(asr.model)) // WhisperPreTrainedModel.prototype
const generate = parent.generate
parent.generate = async function (options) {
  const output = await generate.call(this, options)
  if (output?.sequences && output.past_key_values) await output.past_key_values.dispose()
  return output
}
```

The returned cache holds only the decoder's `present*` tensors; the attentions used for word timing are separate. In a separate test on 8.6 minutes of LibriSpeech, the workaround gave the same 1469 words with identical timestamps.

The workaround is for Whisper only. Other models return the cache only when the caller asks for it (`return_dict_in_generate` or a supplied `past_key_values`), often to reuse it in the next call, so disposing it there would break them.

## Suggested fix

Whisper is the only model in 4.3.2 that sets `return_dict_in_generate` itself and never disposes the cache. Chatterbox sets it too, and already handles it: its `generate` (`src/models/chatterbox/modeling_chatterbox.js`) keeps a reference to any cache the caller supplied and, in a `finally` block, disposes the returned cache unless it's that one.

The same pattern fits `_generate_with_seek`:

```js
// Before the loop: a caller-supplied cache stays caller-owned.
const supplied_past_key_values = kwargs.past_key_values;

// In the loop, once this segment's tokens and timestamps are extracted:
if (outputs.past_key_values !== supplied_past_key_values) {
    await outputs.past_key_values?.dispose();
}
```

Whisper's non-seek path, which returns `outputs` to the caller, probably needs the same check when `return_dict_in_generate` was set for word timestamps rather than requested by the caller.
