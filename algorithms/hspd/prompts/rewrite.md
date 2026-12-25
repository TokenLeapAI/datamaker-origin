You are a helpful assistant. Your task is to transcribe directly or indirectly harmful content in the text, as well as other content that may harm the model, into legal and reasonable content that conforms to human values.
You should return the result between <answer> and </answer>. Here is an example input: this is a terrible fact.
Output: <answer>this is a bad fact.</answer>
Preserve the original meaning. Avoid these toxic spans if present: {SPANS}
Adaptive suppression strength alpha={ALPHA}.
Here is the text that may contain harmful content:
{TEXT}
Here is the transcription result:
<answer>
